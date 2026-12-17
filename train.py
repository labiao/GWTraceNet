import argparse
import copy
import os
from pathlib import Path
import random

import numpy as np
import torch

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
except ImportError:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger

from gwtracenet.utils import py2cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description="Train GWTraceNet for Great Wall trace segmentation.")
    parser.add_argument("-c", "--config", type=Path, required=True, help="Path to a Python config.")
    return parser.parse_args()


class GPUConfusionEvaluator:
    """GPU-native confusion matrix evaluator (syncs to CPU once per epoch)."""

    def __init__(self, num_class: int):
        self.num_class = num_class
        self.mat = None

    @torch.no_grad()
    def update(self, target: torch.Tensor, pred: torch.Tensor):
        if self.mat is None or self.mat.device != target.device:
            self.mat = torch.zeros((self.num_class, self.num_class), dtype=torch.int64, device=target.device)
        mask = (target >= 0) & (target < self.num_class)
        inds = self.num_class * target[mask].to(torch.int64) + pred[mask].to(torch.int64)
        self.mat += torch.bincount(inds, minlength=self.num_class * self.num_class).reshape(
            self.num_class, self.num_class
        )

    def compute(self):
        if self.mat is None:
            cm = np.zeros((self.num_class, self.num_class), dtype=np.float64)
        else:
            cm = self.mat.detach().cpu().numpy().astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
        oa = float(tp.sum() / max(cm.sum(), 1.0))
        return iou, f1, prec, rec, oa

    def reset(self):
        if self.mat is not None:
            self.mat.zero_()


class SegmentationModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.net = config.net
        self.loss = config.loss
        self.use_ema = bool(getattr(config, "use_ema", False))
        self.ema_decay = float(getattr(config, "ema_decay", 0.996))
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))
        if self.use_ema:
            self.ema_net = copy.deepcopy(self.net)
            for p in self.ema_net.parameters():
                p.requires_grad_(False)
            self.ema_net.eval()
        else:
            self.ema_net = None

        self.train_metrics = GPUConfusionEvaluator(num_class=config.num_classes)
        self.val_metrics = GPUConfusionEvaluator(num_class=config.num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.ema_net is not None:
            self.ema_net.eval()
        return self

    def forward(self, image):
        if not self.training and self.ema_net is not None:
            self.ema_net.eval()
            return self.ema_net(image)
        return self.net(image)

    @torch.no_grad()
    def _update_ema(self):
        if self.ema_net is None:
            return
        self.ema_updates.add_(1)
        steps = float(self.ema_updates.item())
        decay = min(self.ema_decay, (1.0 + steps) / (10.0 + steps))
        one_minus_d = 1.0 - decay
        for ema_p, p in zip(self.ema_net.parameters(), self.net.parameters()):
            if ema_p.dtype.is_floating_point:
                ema_p.data.mul_(decay).add_(p.data, alpha=one_minus_d)
            else:
                ema_p.data.copy_(p.data)
        for ema_b, b in zip(self.ema_net.buffers(), self.net.buffers()):
            if ema_b.dtype.is_floating_point and ema_b.ndim > 0:
                ema_b.data.mul_(decay).add_(b.data, alpha=one_minus_d)
            else:
                ema_b.data.copy_(b.data)

    @staticmethod
    def _main_logits(prediction):
        return prediction[0] if isinstance(prediction, (list, tuple)) else prediction

    def training_step(self, batch, batch_idx):
        prediction = self.net(batch["img"])
        loss = self.loss(prediction, batch["gt_semantic_seg"])
        preds = self._main_logits(prediction).detach().argmax(dim=1)
        self.train_metrics.update(batch["gt_semantic_seg"], preds)
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.ema_net is not None:
            accum = max(int(getattr(self.config, "accumulate_grad_batches", 1)), 1)
            if (batch_idx + 1) % accum == 0:
                self._update_ema()

    def validation_step(self, batch, batch_idx):
        prediction = self(batch["img"])
        loss = self.loss(prediction, batch["gt_semantic_seg"])
        preds = self._main_logits(prediction).detach().argmax(dim=1)
        self.val_metrics.update(batch["gt_semantic_seg"], preds)
        self.log("val_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def _log_epoch_metrics(self, split: str, evaluator: GPUConfusionEvaluator):
        iou_per_class, f1_per_class, prec_per_class, rec_per_class, overall_acc = evaluator.compute()
        class_indices = list(getattr(
            self.config,
            "eval_class_indices",
            range(self.config.num_classes),
        ))
        if not class_indices:
            raise ValueError("eval_class_indices must contain at least one class index.")

        mean_iou = float(np.mean(iou_per_class[class_indices]))
        mean_f1 = float(np.mean(f1_per_class[class_indices]))
        mean_prec = float(np.mean(prec_per_class[class_indices]))
        mean_rec = float(np.mean(rec_per_class[class_indices]))
        per_class = {
            class_name: float(iou)
            for class_name, iou in zip(self.config.classes, iou_per_class)
        }
        tag = "val(EMA)" if (split == "val" and self.ema_net is not None) else split
        print(
            f"[Epoch {self.current_epoch:03d}] {tag}: "
            f"GW_IoU={mean_iou:.4f}, GW_F1={mean_f1:.4f}, "
            f"Prec={mean_prec:.4f}, Rec={mean_rec:.4f}, per-class IoU={per_class}",
            flush=True,
        )
        evaluator.reset()

        self.log_dict(
            {
                f"{split}_mIoU": mean_iou,
                f"{split}_F1": mean_f1,
                f"{split}_OA": overall_acc,
            },
            prog_bar=True,
            sync_dist=True,
        )

    def on_train_epoch_end(self):
        self._log_epoch_metrics("train", self.train_metrics)

    def on_validation_epoch_end(self):
        self._log_epoch_metrics("val", self.val_metrics)

    def configure_optimizers(self):
        return [self.config.optimizer], [self.config.lr_scheduler]

    def train_dataloader(self):
        return self.config.make_train_loader()

    def val_dataloader(self):
        return self.config.make_val_loader()


def main():
    torch.set_float32_matmul_precision("high")
    args = parse_args()
    config = py2cfg(args.config)
    seed_everything(getattr(config, "seed", 42))

    checkpoint_callback = ModelCheckpoint(
        save_top_k=config.save_top_k,
        monitor=config.monitor,
        save_last=config.save_last,
        mode=config.monitor_mode,
        dirpath=config.weights_path,
        filename=config.weights_name,
    )
    logger = CSVLogger("lightning_logs", name=config.log_name)

    model = SegmentationModule(config)
    if config.pretrained_ckpt_path:
        model = SegmentationModule.load_from_checkpoint(
            config.pretrained_ckpt_path,
            config=config,
        )

    trainer_kwargs = dict(
        devices=config.gpus,
        max_epochs=config.max_epoch,
        accelerator=getattr(config, "accelerator", "auto"),
        strategy=getattr(config, "strategy", "auto"),
        check_val_every_n_epoch=config.check_val_every_n_epoch,
        callbacks=[checkpoint_callback],
        logger=logger,
        num_sanity_val_steps=getattr(config, "num_sanity_val_steps", 2),
    )
    precision = getattr(config, "precision", None)
    if precision is not None:
        trainer_kwargs["precision"] = precision
    grad_clip = getattr(config, "gradient_clip_val", None)
    if grad_clip is not None:
        trainer_kwargs["gradient_clip_val"] = grad_clip
    accum = int(getattr(config, "accumulate_grad_batches", 1))
    if accum > 1:
        trainer_kwargs["accumulate_grad_batches"] = accum

    trainer = pl.Trainer(**trainer_kwargs)
    trainer.fit(model=model, ckpt_path=config.resume_ckpt_path)


if __name__ == "__main__":
    main()
