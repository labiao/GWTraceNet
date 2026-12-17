"""Common building blocks and parameter-free 2D Haar wavelet operators."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        bias: bool = False,
    ):
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=bias,
            )
        )


class ConvBN(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        norm_layer=nn.BatchNorm2d,
        bias: bool = False,
    ):
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=bias,
            ),
            norm_layer(out_channels),
        )


class ConvBNSiLU(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        stride: int = 1,
        norm_layer=nn.BatchNorm2d,
        bias: bool = False,
    ):
        padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=bias,
            ),
            norm_layer(out_channels),
            nn.SiLU(inplace=True),
        )


class ResidualBlock(nn.Module):
    """Two-layer ConvBN residual refinement block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        if_downsample: bool = False,
    ):
        super().__init__()
        self.if_downsample = if_downsample
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if if_downsample
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.if_downsample else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class LayerNorm2d(nn.Module):
    """Channel-first LayerNorm for (B, C, H, W) feature maps."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class HaarDWT2d(nn.Module):
    """Parameter-free orthogonal 2D Haar Discrete Wavelet Transform (odd-size safe)."""

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            mode = "reflect" if (h > 1 and w > 1) else "replicate"
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)

        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 + x01 - x10 - x11) * 0.5
        hl = (x00 - x01 + x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh


class HaarIDWT2d(nn.Module):
    """Exact inverse 2D Haar Discrete Wavelet Transform."""

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        target_size=None,
    ) -> torch.Tensor:
        b, c, h2, w2 = ll.shape
        y00 = (ll + lh + hl + hh) * 0.5
        y01 = (ll + lh - hl - hh) * 0.5
        y10 = (ll - lh + hl - hh) * 0.5
        y11 = (ll - lh - hl + hh) * 0.5

        row0 = torch.stack([y00, y01], dim=-1).reshape(b, c, h2, w2 * 2)
        row1 = torch.stack([y10, y11], dim=-1).reshape(b, c, h2, w2 * 2)
        out = torch.stack([row0, row1], dim=-2).reshape(b, c, h2 * 2, w2 * 2)

        if target_size is not None:
            th, tw = target_size
            out = out[:, :, :th, :tw]
        return out
