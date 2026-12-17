"""Wavelet-Enhanced Global Aggregation (WEGA) module (GWTraceNet Section IV-B).

Consists of two stages:
  1. WaveletAxisAggregation (WAA): 2D Haar DWT -> four subband Axis Routers
     (GAP + AvgPool_W + AvgPool_H with 1x1 projections and Softmax cross-level
     weighting) -> Haar IDWT -> T'_4.
  2. StripGatedGlobalAttention (SGGA): 3-layer global bottleneck transformer
     combining Pre-LN MHSA with Strip-Gated FFN (DW 3x3, DW 1x7, DW 7x1, and
     Identity modulated by a GELU gate).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.layers import DropPath
except ImportError:
    from timm.models.layers import DropPath

from .common import HaarDWT2d, HaarIDWT2d, LayerNorm2d


class _SubbandAxisRouter(nn.Module):
    """Subband-dedicated Axis Router for cross-level DINOv2 aggregation."""

    def __init__(
        self,
        channels: int,
        num_branches: int = 4,
        reduction: int = 8,
        use_energy: bool = False,
        use_axis: bool = True,
    ):
        super().__init__()
        self.num_branches = num_branches
        self.use_energy = use_energy
        self.use_axis = use_axis
        mid = max(channels // reduction, 16)

        self.ch_net = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, num_branches * channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.ch_net[-1].weight)
        nn.init.zeros_(self.ch_net[-1].bias)

        if self.use_axis:
            self.axis_h = nn.Sequential(
                nn.Conv2d(channels, mid, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, num_branches, kernel_size=1, bias=True),
            )
            self.axis_w = nn.Sequential(
                nn.Conv2d(channels, mid, kernel_size=1, bias=False),
                nn.SiLU(inplace=True),
                nn.Conv2d(mid, num_branches, kernel_size=1, bias=True),
            )
            nn.init.zeros_(self.axis_h[-1].weight)
            nn.init.zeros_(self.axis_h[-1].bias)
            nn.init.zeros_(self.axis_w[-1].weight)
            nn.init.zeros_(self.axis_w[-1].bias)
        else:
            self.axis_h = None
            self.axis_w = None

    def forward(self, subbands):
        b, c, h, w = subbands[0].shape
        stacked = torch.stack(subbands, dim=1)  # (B, K, C, H', W')
        u = stacked.mean(dim=1)
        stat = u.abs() if self.use_energy else u

        g_s = F.adaptive_avg_pool2d(stat, 1)
        logits = self.ch_net(g_s).view(b, self.num_branches, c, 1, 1)

        if self.use_axis:
            h_s = F.adaptive_avg_pool2d(stat, (h, 1))
            w_s = F.adaptive_avg_pool2d(stat, (1, w))
            w_h = self.axis_h(h_s).unsqueeze(2)
            w_w = self.axis_w(w_s).unsqueeze(2)
            logits = logits + w_h + w_w

        gates = F.softmax(logits, dim=1)
        return (stacked * gates).sum(dim=1)


class WaveletAxisAggregation(nn.Module):
    """WEGA Stage 1: Wavelet-Axis Aggregation (WAA)."""

    def __init__(
        self,
        channels: int,
        num_branches: int = 4,
        reduction: int = 8,
        use_dwt: bool = True,
        use_axis: bool = True,
    ):
        super().__init__()
        self.num_branches = num_branches
        self.use_dwt = use_dwt
        self.use_axis = use_axis

        if self.use_dwt:
            self.dwt = HaarDWT2d()
            self.idwt = HaarIDWT2d()
            self.ll_router = _SubbandAxisRouter(
                channels, num_branches, reduction=reduction, use_energy=False, use_axis=use_axis
            )
            self.lh_router = _SubbandAxisRouter(
                channels, num_branches, reduction=reduction, use_energy=True, use_axis=use_axis
            )
            self.hl_router = _SubbandAxisRouter(
                channels, num_branches, reduction=reduction, use_energy=True, use_axis=use_axis
            )
            self.hh_router = _SubbandAxisRouter(
                channels, num_branches, reduction=reduction, use_energy=True, use_axis=use_axis
            )
            self.spatial_router = None
        else:
            self.dwt = None
            self.idwt = None
            self.spatial_router = _SubbandAxisRouter(
                channels, num_branches, reduction=reduction, use_energy=False, use_axis=use_axis
            )

    def forward(self, features):
        assert len(features) == self.num_branches
        if not self.use_dwt:
            fused_t4 = self.spatial_router(features)
            out = list(features)
            out[-1] = fused_t4
            return out

        h, w = features[0].shape[-2:]
        ll_l, lh_l, hl_l, hh_l = [], [], [], []
        for feat in features:
            ll, lh, hl, hh = self.dwt(feat)
            ll_l.append(ll)
            lh_l.append(lh)
            hl_l.append(hl)
            hh_l.append(hh)

        fused_t4 = self.idwt(
            self.ll_router(ll_l),
            self.lh_router(lh_l),
            self.hl_router(hl_l),
            self.hh_router(hh_l),
            target_size=(h, w),
        )
        out = list(features)
        out[-1] = fused_t4
        return out


class StripGatedFFN(nn.Module):
    """Strip-Gated Feed-Forward Network with parallel 3x3, 1x7, 7x1, and identity branches."""

    def __init__(self, dim: int, mlp_ratio: float = 2.5, dropout: float = 0.1):
        super().__init__()
        hidden = (int(dim * mlp_ratio) // 4) * 4
        self.g_dim = hidden // 4

        self.pw1 = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=True)
        self.dw_loc = nn.Conv2d(self.g_dim, self.g_dim, kernel_size=3, padding=1, groups=self.g_dim)
        self.dw_h = nn.Conv2d(self.g_dim, self.g_dim, kernel_size=(1, 7), padding=(0, 3), groups=self.g_dim)
        self.dw_v = nn.Conv2d(self.g_dim, self.g_dim, kernel_size=(7, 1), padding=(3, 0), groups=self.g_dim)
        self.drop = nn.Dropout2d(dropout)
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.pw1(x).chunk(2, dim=1)
        v1, v2, v3, v4 = val.split(self.g_dim, dim=1)
        v_dir = torch.cat([self.dw_loc(v1), self.dw_h(v2), self.dw_v(v3), v4], dim=1)
        return self.pw2(self.drop(F.gelu(gate) * v_dir))


class StandardFFN(nn.Module):
    """Parameter-matched standard FFN (1x1 -> GELU -> 1x1) for optional ablation."""

    def __init__(self, dim: int, mlp_ratio: float = 2.5, dropout: float = 0.1):
        super().__init__()
        strip_hidden = (int(dim * mlp_ratio) // 4) * 4
        hidden = int(strip_hidden * 1.5)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1, bias=True)
        self.drop = nn.Dropout2d(dropout)
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw2(self.drop(F.gelu(self.pw1(x))))


class StripGatedGlobalAttentionLayer(nn.Module):
    """Single Strip-Gated Global Attention block (Pre-LN MHSA + Strip-Gated FFN)."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 8,
        mlp_ratio: float = 2.5,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        ffn_type: str = "strip_gated",
    ):
        super().__init__()
        self.norm1 = LayerNorm2d(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dp1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        self.norm2 = LayerNorm2d(d_model)
        if ffn_type == "strip_gated":
            self.ffn = StripGatedFFN(d_model, mlp_ratio=mlp_ratio, dropout=dropout)
        elif ffn_type == "standard":
            self.ffn = StandardFFN(d_model, mlp_ratio=mlp_ratio, dropout=dropout)
        else:
            raise ValueError(f"Unsupported ffn_type: {ffn_type}")
        self.dp2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        t = self.norm1(x).flatten(2).transpose(1, 2)
        attn_out, _ = self.self_attn(t, t, t, need_weights=False)
        x = x + self.dp1(attn_out.transpose(1, 2).reshape(b, c, h, w))
        x = x + self.dp2(self.ffn(self.norm2(x)))
        return x


class StripGatedGlobalAttention(nn.Module):
    """WEGA Stage 2: Stacked Strip-Gated Global Attention (3 layers by default)."""

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        mlp_ratio: float = 2.5,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
        ffn_type: str = "strip_gated",
    ):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0.0, drop_path_rate, num_layers)]
        self.layers = nn.ModuleList([
            StripGatedGlobalAttentionLayer(
                d_model=d_model,
                nhead=nhead,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                drop_path=dpr[i],
                ffn_type=ffn_type,
            )
            for i in range(num_layers)
        ])
        self.norm = LayerNorm2d(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
