"""Gated Context Refinement (GCR) module (GWTraceNet Section IV-D).

Applies stacked large-kernel (7x7) depthwise-grouped gated convolutional blocks
with expansion ratio r = 8/3 followed by LayerNorm.
"""

from functools import partial

import torch
import torch.nn as nn

try:
    from timm.layers import DropPath, trunc_normal_
except ImportError:
    from timm.models.layers import DropPath, trunc_normal_


def _init_gcr_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
        if module.weight is not None:
            nn.init.constant_(module.weight, 1.0)


class GatedConvBlock(nn.Module):
    """Large-kernel gated convolutional block (adapted from MambaOut)."""

    def __init__(
        self,
        dim: int,
        expansion_ratio: float = 8 / 3,
        kernel_size: int = 7,
        conv_ratio: float = 1.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        act_layer=nn.GELU,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.norm = norm_layer(dim)
        hidden = int(expansion_ratio * dim)
        self.fc1 = nn.Linear(dim, hidden * 2)
        self.act = act_layer()
        conv_channels = int(conv_ratio * dim)
        self.split_indices = (hidden, hidden - conv_channels, conv_channels)
        self.conv7 = nn.Conv2d(
            conv_channels,
            conv_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=conv_channels,
        )
        self.fc2 = nn.Linear(hidden, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x  # (B, H, W, C)
        x = self.norm(x)
        g, i, c = torch.split(self.fc1(x), self.split_indices, dim=-1)
        c = c.permute(0, 3, 1, 2)
        c = self.conv7(c)
        c = c.permute(0, 2, 3, 1)
        x = self.fc2(self.act(g) * torch.cat((i, c), dim=-1))
        x = self.drop_path(x)
        return x + shortcut


class GatedContextRefinement(nn.Module):
    """Stacked GatedConvBlock sequence for local context refinement."""

    def __init__(
        self,
        dim: int = 128,
        depth: int = 3,
        expansion_ratio: float = 8 / 3,
        kernel_size: int = 7,
        drop_path_rate: float = 0.1,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            GatedConvBlock(
                dim=dim,
                expansion_ratio=expansion_ratio,
                kernel_size=kernel_size,
                conv_ratio=1.0,
                drop_path=drop_path_rate,
            )
            for _ in range(depth)
        ])
        self.norm_f = nn.LayerNorm(dim, eps=norm_eps)
        self.apply(_init_gcr_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = x.permute(0, 2, 3, 1)  # (B, H, W, C)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.norm_f(hidden)
        return hidden.permute(0, 3, 1, 2).contiguous()
