"""Composite training loss for GWTraceNet (Eqs. 2-3):

    L_total = L_main + lambda_g * L_global + lambda_p * L_prior
    where:
      - L_main   = L_CE + L_Dice  (pixel-wise cross-entropy + foreground Dice)
      - L_global = area-fraction Soft-BCE on the D_4 global auxiliary head
      - L_prior  = mean area-fraction Soft-BCE on the PGCF foreground prior heads
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GWTraceNetLoss(nn.Module):
    """Joint main, global auxiliary, and prior supervision loss."""

    def __init__(
        self,
        ignore_index: int = 2,
        ce_smooth: float = 0.05,
        w_ce: float = 1.0,
        w_dice: float = 1.0,
        lambda_g: float = 0.30,
        lambda_p: float = 0.04,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.ce_smooth = ce_smooth
        self.w_ce = w_ce
        self.w_dice = w_dice
        self.lambda_g = lambda_g
        self.lambda_p = lambda_p
        self.smooth = smooth

    def _main_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        valid = targets != self.ignore_index
        safe_targets = targets.clamp(0, logits.shape[1] - 1)
        valid_f = valid.float()
        denom = valid_f.sum().clamp_min(1.0)

        log_probs = F.log_softmax(logits, dim=1)
        nll = -log_probs.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
        if self.ce_smooth > 0.0:
            smooth_loss = -log_probs.mean(dim=1)
            ce_map = (1.0 - self.ce_smooth) * nll + self.ce_smooth * smooth_loss
        else:
            ce_map = nll
        ce_loss = (ce_map * valid_f).sum() / denom

        probs = log_probs.exp()
        p_fg = probs[:, 1:2] * valid_f.unsqueeze(1)
        y_fg = ((targets == 1) & valid).float().unsqueeze(1)
        inter = (p_fg * y_fg).sum()
        dice_loss = 1.0 - (2.0 * inter + self.smooth) / (p_fg.sum() + y_fg.sum() + self.smooth)

        return self.w_ce * ce_loss + self.w_dice * dice_loss

    def _area_fraction_bce(self, aux_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Area-fraction Soft-BCE via average pooling to preserve narrow trace occupancy."""
        aux_logits = aux_logits.float()
        h_a, w_a = aux_logits.shape[-2:]
        valid = (targets != self.ignore_index).float().unsqueeze(1)
        y_fg = ((targets == 1) & (targets != self.ignore_index)).float().unsqueeze(1)

        y_area = F.adaptive_avg_pool2d(y_fg, (h_a, w_a))
        valid_a = (F.adaptive_avg_pool2d(valid, (h_a, w_a)) > 0.5).float()

        fg_logit = aux_logits[:, 1:2] - aux_logits[:, 0:1] if aux_logits.shape[1] == 2 else aux_logits
        bce = F.binary_cross_entropy_with_logits(fg_logit, y_area, reduction="none")
        return (bce * valid_a).sum() / valid_a.sum().clamp_min(1.0)

    def forward(self, logits, labels: torch.Tensor) -> torch.Tensor:
        if isinstance(logits, (list, tuple)):
            logit_main = logits[0]
            loss = self._main_loss(logit_main, labels)
            if len(logits) >= 2 and self.lambda_g > 0.0:
                loss = loss + self.lambda_g * self._area_fraction_bce(logits[1], labels)
            if len(logits) > 2 and self.lambda_p > 0.0:
                prior_logits = [p for p in logits[2:] if p is not None]
                if prior_logits:
                    prior_loss = sum(self._area_fraction_bce(p, labels) for p in prior_logits) / len(prior_logits)
                    loss = loss + self.lambda_p * prior_loss
            return loss
        return self._main_loss(logits, labels)
