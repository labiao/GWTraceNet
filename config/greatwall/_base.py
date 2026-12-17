import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from gwtracenet.datasets import (
    CLASSES,
    GreatWallDataset,
    train_aug,
    val_aug,
)
from gwtracenet.losses import GWTraceNetLoss
from gwtracenet.models import GWTraceNet


REGION_DIR_CANDIDATES = {
    "beijing": ("greatwall_beijing",),
    "bj": ("greatwall_beijing",),
    "hebei": ("greatwall_hebei", "greatwall_hebeimini"),
    "hb": ("greatwall_hebei", "greatwall_hebeimini"),
    "gansu": ("greatwall_gansu", "greatwall_gansu_latest_25"),
    "gs": ("greatwall_gansu", "greatwall_gansu_latest_25"),
}


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _resolve_data_root(region: str) -> Path:
    explicit = os.getenv("GREAT_WALL_DATA_ROOT")
    if explicit:
        return Path(explicit)
    candidates = REGION_DIR_CANDIDATES.get(region.lower(), (f"greatwall_{region}",))
    for folder in candidates:
        candidate = Path("./data") / folder
        if candidate.exists():
            return candidate
    return Path("./data") / candidates[0]


def _build_param_groups(
    net: torch.nn.Module,
    lr: float,
    weight_decay: float,
    backbone_lr: float,
    backbone_weight_decay: float,
):
    backbone_params = []
    other_params = []
    for name, param in net.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone.backbone."):
            backbone_params.append(param)
        else:
            other_params.append(param)

    groups = []
    if other_params:
        groups.append({"params": other_params, "lr": lr, "weight_decay": weight_decay})
    if backbone_params:
        groups.append(
            {
                "params": backbone_params,
                "lr": backbone_lr,
                "weight_decay": backbone_weight_decay,
            }
        )
    return groups


def build_config():
    experiment_name = os.getenv("GWTRACENET_EXP_NAME", "gwtracenet")
    region = os.getenv("GREAT_WALL_REGION", "beijing")
    data_root = _resolve_data_root(region)

    dinov2_weight_path = os.getenv(
        "GWTRACENET_DINOV2_WEIGHTS",
        "./model_weights/dinov2_small.pth",
    )
    backbone_type = os.getenv("GWTRACENET_BACKBONE", "dinov2")
    backbone_name = os.getenv("GWTRACENET_BACKBONE_NAME") or None
    backbone_weight_path = os.getenv("GWTRACENET_BACKBONE_WEIGHTS") or None
    backbone_grad_ckpt = _env_flag("GWTRACENET_BACKBONE_GRAD_CKPT", default=True)
    num_workers = int(os.getenv("GWTRACENET_NUM_WORKERS", "6"))

    max_epoch = int(os.getenv("GWTRACENET_MAX_EPOCH", "200"))
    train_batch_size = int(os.getenv("GWTRACENET_BATCH_SIZE", "8"))
    val_batch_size = int(os.getenv("GWTRACENET_VAL_BATCH_SIZE", str(train_batch_size)))
    test_batch_size = int(os.getenv("GWTRACENET_TEST_BATCH_SIZE", "4"))
    accum_grad = int(os.getenv("GWTRACENET_ACCUM_GRAD", "1"))

    lr = float(os.getenv("GWTRACENET_LR", "6e-4"))
    backbone_lr = float(os.getenv("GWTRACENET_BACKBONE_LR", "6e-6"))
    weight_decay = float(os.getenv("GWTRACENET_WD", "6e-4"))
    backbone_weight_decay = float(os.getenv("GWTRACENET_BB_WD", "6e-4"))

    num_classes = len(CLASSES)
    ignore_index = num_classes

    weights_name = experiment_name
    weights_path = str(Path("model_weights") / "gwtracenet" / region / experiment_name)
    test_weights_name = weights_name
    log_name = f"greatwall/{region}/{experiment_name}"

    net = GWTraceNet(
        num_classes=num_classes,
        depth=int(os.getenv("GWTRACENET_GCR_DEPTH", "3")),
        pretrained=_env_flag("GWTRACENET_PRETRAINED", default=True),
        backbone_type=backbone_type,
        backbone_name=backbone_name,
        dinov2_weight_path=dinov2_weight_path,
        backbone_weight_path=backbone_weight_path,
        backbone_grad_ckpt=backbone_grad_ckpt,
        use_wega=_env_flag("GWTRACENET_USE_WEGA", default=True),
        use_pgcf=_env_flag("GWTRACENET_USE_PGCF", default=True),
        use_gcr=_env_flag("GWTRACENET_USE_GCR", default=True),
        supervise_priors=_env_flag("GWTRACENET_SUPERVISE_PRIORS", default=True),
        wega_use_waa=_env_flag("GWTRACENET_WEGA_USE_WAA", default=True),
        wega_use_sgga=_env_flag("GWTRACENET_WEGA_USE_SGGA", default=True),
        wega_use_dwt=_env_flag("GWTRACENET_WEGA_USE_DWT", default=True),
        wega_use_axis=_env_flag("GWTRACENET_WEGA_USE_AXIS", default=True),
        wega_ffn_type=os.getenv("GWTRACENET_WEGA_FFN_TYPE", "strip_gated").strip().lower(),
        pgcf_use_pgp=_env_flag("GWTRACENET_PGCF_USE_PGP", default=True),
        pgcf_use_fge=_env_flag("GWTRACENET_PGCF_USE_FGE", default=True),
        pgcf_use_bgs=_env_flag("GWTRACENET_PGCF_USE_BGS", default=True),
    )

    loss = GWTraceNetLoss(
        ignore_index=ignore_index,
        ce_smooth=float(os.getenv("GWTRACENET_CE_SMOOTH", "0.05")),
        w_ce=float(os.getenv("GWTRACENET_W_CE", "1.0")),
        w_dice=float(os.getenv("GWTRACENET_W_DICE", "1.0")),
        lambda_g=float(os.getenv("GWTRACENET_LAMBDA_G", "0.30")),
        lambda_p=float(os.getenv("GWTRACENET_LAMBDA_P", "0.04")),
    )

    mosaic_ratio = float(os.getenv("GWTRACENET_MOSAIC_RATIO", "0.25"))

    def make_train_loader():
        train_dataset = GreatWallDataset(
            data_root=data_root / "train",
            mode="train",
            mosaic_ratio=mosaic_ratio,
            transform=train_aug,
        )
        return DataLoader(
            dataset=train_dataset,
            batch_size=train_batch_size,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            shuffle=True,
            drop_last=True,
        )

    def make_val_dataset():
        return GreatWallDataset(
            data_root=data_root / "test",
            mode="val",
            transform=val_aug,
        )

    def make_val_loader():
        val_dataset = make_val_dataset()
        return DataLoader(
            dataset=val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            drop_last=False,
        )

    def make_test_dataset(input_dir=None):
        target_root = Path(input_dir) if input_dir is not None else (data_root / "test")
        return GreatWallDataset(
            data_root=target_root,
            mode="test",
            transform=val_aug,
        )

    param_groups = _build_param_groups(
        net=net,
        lr=lr,
        weight_decay=weight_decay,
        backbone_lr=backbone_lr,
        backbone_weight_decay=backbone_weight_decay,
    )
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max_epoch,
        eta_min=1e-6,
    )

    gpu_env = os.getenv("GWTRACENET_GPUS", "1")
    gpus = int(gpu_env) if gpu_env.isdigit() else gpu_env

    return {
        "seed": int(os.getenv("GWTRACENET_SEED", "42")),
        "max_epoch": max_epoch,
        "train_batch_size": train_batch_size,
        "val_batch_size": val_batch_size,
        "test_batch_size": test_batch_size,
        "num_classes": num_classes,
        "classes": CLASSES,
        "eval_class_indices": [1],
        "weights_name": weights_name,
        "weights_path": weights_path,
        "test_weights_name": test_weights_name,
        "log_name": log_name,
        "monitor": "val_mIoU",
        "monitor_mode": "max",
        "save_top_k": 1,
        "save_last": True,
        "check_val_every_n_epoch": int(os.getenv("GWTRACENET_VAL_EVERY", "1")),
        "pretrained_ckpt_path": os.getenv("GWTRACENET_PRETRAINED_CKPT") or None,
        "resume_ckpt_path": os.getenv("GWTRACENET_RESUME_CKPT") or None,
        "gpus": gpus,
        "accelerator": "gpu" if torch.cuda.is_available() else "auto",
        "strategy": "auto",
        "precision": os.getenv("GWTRACENET_PRECISION", "16-mixed"),
        "gradient_clip_val": 1.0,
        "accumulate_grad_batches": accum_grad,
        "use_ema": _env_flag("GWTRACENET_USE_EMA", default=False),
        "ema_decay": float(os.getenv("GWTRACENET_EMA_DECAY", "0.996")),
        "net": net,
        "loss": loss,
        "make_train_loader": make_train_loader,
        "make_val_dataset": make_val_dataset,
        "make_val_loader": make_val_loader,
        "make_test_dataset": make_test_dataset,
        "optimizer": optimizer,
        "lr_scheduler": lr_scheduler,
    }
