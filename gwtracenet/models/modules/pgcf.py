"""Prior-Guided Complementary Fusion (PGCF) module (GWTraceNet Section IV-C).

Consists of two stages:
  1. Prior-Guided Purification (PGP):
       - PriorHead predicts foreground probability P_fg and P_bg = 1 - P_fg from D_{i+1}.
       - Foreground Enhancement (FGE) refines (D_{i+1} + E_i) * P_fg residually on D_{i+1}.
       - Background Suppression (BGS) suppresses decoder-confirmed clutter in E_i * P_bg.
  2. Directional Spatial-Channel Complementary Attention:
       - SA: parallel Conv 1x7 + Conv 7x1 + Conv 3x3 on channel avg/max descriptors.
       - CA: shared 2-layer 1x1 ReLU MLP on AvgPool + MaxPool descriptors.
       - Channel Reordering (CR) + GC 7x7 + single Sigmoid -> AM_cf.
       - Complementary fusion: Conv 1x1(S_i + D_hat * AM_cf + E_hat * (1 - AM_cf)).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorGuidedComplementaryFusion(nn.Module):
    """Prior-Guided Complementary Fusion (PGCF)."""

    def __init__(
        self,
        dim: int,
        reduction: int = 8,
        strip_kernel: int = 7,
        use_pgp: bool = True,
        use_fge: bool = True,
        use_bgs: bool = True,
    ):
        super().__init__()
        mid = max(dim // reduction, 16)
        pad = strip_kernel // 2
        self.use_pgp = use_pgp
        self.use_fge = use_pgp and use_fge
        self.use_bgs = use_pgp and use_bgs

        # Stage 1: Prior-Guided Purification (PGP)
        if self.use_pgp:
            self.prior_head = nn.Sequential(
                nn.Conv2d(dim, mid, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, 1, kernel_size=1, bias=True),
            )
        else:
            self.prior_head = None

        if self.use_fge:
            self.fge = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
                nn.BatchNorm2d(dim),
                nn.SiLU(inplace=True),
                nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            )
            self.fg_scale = nn.Parameter(torch.zeros(1, dim, 1, 1))
        else:
            self.fge = None
            self.fg_scale = None

        if self.use_bgs:
            self.bgs_feat = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
                nn.BatchNorm2d(dim),
                nn.SiLU(inplace=True),
                nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            )
            self.bgs_gate = nn.Sequential(
                nn.Conv2d(dim * 2, mid, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, dim, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            self.bg_scale = nn.Parameter(torch.zeros(1, dim, 1, 1))
        else:
            self.bgs_feat = None
            self.bgs_gate = None
            self.bg_scale = None

        # Stage 2: Directional Spatial-Channel Complementary Attention
        self.ca_mlp = nn.Sequential(
            nn.Conv2d(dim, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, dim, kernel_size=1, bias=True),
        )
        self.sa_h = nn.Conv2d(
            2, 1, kernel_size=(1, strip_kernel), padding=(0, pad), padding_mode="reflect", bias=True
        )
        self.sa_v = nn.Conv2d(
            2, 1, kernel_size=(strip_kernel, 1), padding=(pad, 0), padding_mode="reflect", bias=True
        )
        self.sa_loc = nn.Conv2d(
            2, 1, kernel_size=3, padding=1, padding_mode="reflect", bias=True
        )

        # Channel Reordering (CR) + 7x7 Grouped Conv + single Sigmoid
        self.gc7 = nn.Conv2d(
            dim * 2, dim, kernel_size=7, padding=3, padding_mode="reflect", groups=dim, bias=True
        )
        self.out_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def forward(self, d_up: torch.Tensor, e_skip: torch.Tensor, return_prior: bool = False):
        b, c, h, w = d_up.shape

        prior_logit = None
        if self.use_pgp:
            prior_logit = self.prior_head(d_up)
            p_fg = torch.sigmoid(prior_logit)
            p_bg = 1.0 - p_fg

            if self.use_fge:
                d_hat = d_up + self.fg_scale * self.fge((d_up + e_skip) * p_fg)
            else:
                d_hat = d_up

            if self.use_bgs:
                bg_feat = self.bgs_feat(e_skip * p_bg)
                bg_gate = self.bgs_gate(torch.cat([d_up, bg_feat], dim=1))
                e_hat = e_skip - self.bg_scale * (bg_gate * bg_feat)
            else:
                e_hat = e_skip
        else:
            d_hat = d_up
            e_hat = e_skip

        s_i = d_up + e_hat
        am_channel = self.ca_mlp(F.adaptive_avg_pool2d(s_i, 1)) + self.ca_mlp(F.adaptive_max_pool2d(s_i, 1))
        s_pool = torch.cat([s_i.mean(dim=1, keepdim=True), s_i.amax(dim=1, keepdim=True)], dim=1)
        am_spatial = self.sa_h(s_pool) + self.sa_v(s_pool) + self.sa_loc(s_pool)

        cr = torch.stack([s_i, am_spatial + am_channel], dim=2).reshape(b, 2 * c, h, w)
        am_cf = torch.sigmoid(self.gc7(cr))

        fused = s_i + d_hat * am_cf + e_hat * (1.0 - am_cf)
        out = self.out_conv(fused)
        if return_prior:
            return out, prior_logit
        return out
