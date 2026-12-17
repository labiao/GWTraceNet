"""Self-contained SAM 3 / SAM 3.1 Perception Encoder ViTDet vision trunk.

Matches Meta's SAM 3.1 Object Multiplex vision trunk (`detector.backbone.vision_backbone.trunk`):
- 32 ViT blocks, embed_dim=1024, num_heads=16, mlp_ratio=4.625 (hidden=4736), patch_size=14
- Windowed attention (window_size=24) with global attention at blocks (7, 15, 23, 31)
- 2D axial RoPE (theta=10000) for both windowed (24x24) and global (scaled by pretrain_grid/grid) blocks
- Tiled 24x24 learned positional embedding (`pos_embed` with 1 CLS + 576 spatial tokens)
- Exact 100% key match with `sam3.1_multiplex_fp16.safetensors` (388 keys, cast to FP32 for AMP)
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def _window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: Tuple[int, int],
    hw: Tuple[int, int],
) -> torch.Tensor:
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def _rope_1d(pos: torch.Tensor, dim: int, theta: float = 10000.0) -> torch.Tensor:
    assert dim % 2 == 0
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=pos.device)
    omega = (1.0 / (theta ** scale)).to(dtype=torch.float32)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float32), omega)
    cos = torch.cos(out)
    sin = torch.sin(out)
    rot = torch.stack([cos, -sin, sin, cos], dim=-1)
    return rot.reshape(*out.shape, 2, 2)


def _rope_2d(
    end_x: int,
    end_y: int,
    dim: int,
    theta: float = 10000.0,
    scale_pos_x: float = 1.0,
    scale_pos_y: float = 1.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """2D axial RoPE matching SAM 3.1 / Flux EmbedND format: [1, 1, HW, dim//2, 2, 2]."""
    t = torch.arange(end_x * end_y, dtype=torch.float32, device=device)
    pos_x = (t % end_x) * scale_pos_x
    pos_y = torch.div(t, end_x, rounding_mode="floor") * scale_pos_y
    emb_x = _rope_1d(pos_x.unsqueeze(0), dim // 2, theta=theta)
    emb_y = _rope_1d(pos_y.unsqueeze(0), dim // 2, theta=theta)
    return torch.cat([emb_x, emb_y], dim=-3).unsqueeze(1)


def _apply_rope(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)
        fc = freqs_cis
        if x_.shape[2] != 1 and fc.shape[2] != 1 and x_.shape[2] != fc.shape[2]:
            fc = fc[:, :, : x_.shape[2]]
        x_out = fc[..., 0] * x_[..., 0] + fc[..., 1] * x_[..., 1]
        return x_out.reshape(*x.shape).to(dtype=x.dtype)

    return _rot(xq), _rot(xk)


class _SAM3MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.625):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _SAM3Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, qkv_bias: bool = True, use_rope: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, freqs_cis: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        if self.use_rope and freqs_cis is not None:
            q, k = _apply_rope(q, k, freqs_cis)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class _SAM3Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.625,
        qkv_bias: bool = True,
        window_size: int = 0,
        use_rope: bool = True,
    ):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _SAM3Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, use_rope=use_rope)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _SAM3MLP(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, freqs_cis: Optional[torch.Tensor] = None) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = _window_partition(x, self.window_size)
            x = x.view(x.shape[0], self.window_size * self.window_size, -1)
            x = self.attn(x, freqs_cis=freqs_cis)
            x = x.view(-1, self.window_size, self.window_size, x.shape[-1])
            x = _window_unpartition(x, self.window_size, pad_hw, (H, W))
        else:
            B, H, W, C = x.shape
            x = x.view(B, H * W, C)
            x = self.attn(x, freqs_cis=freqs_cis)
            x = x.view(B, H, W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class _SAM3PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 1024):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SAM3ViTDetTrunk(nn.Module):
    """SAM 3 / 3.1 ViTDet vision trunk (446.2M params, 32 blocks, patch_size=14)."""

    def __init__(
        self,
        img_size: int = 504,
        patch_size: int = 14,
        embed_dim: int = 1024,
        depth: int = 32,
        num_heads: int = 16,
        mlp_ratio: float = 4.625,
        qkv_bias: bool = True,
        window_size: int = 24,
        global_att_blocks: Sequence[int] = (7, 15, 23, 31),
        use_rope: bool = True,
        pretrain_img_size: int = 336,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.pretrain_grid = pretrain_img_size // patch_size
        self.use_rope = use_rope
        self.grad_checkpointing = grad_checkpointing
        self.global_att_blocks = set(global_att_blocks)

        self.patch_embed = _SAM3PatchEmbed(patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        num_patches = self.pretrain_grid * self.pretrain_grid + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.ln_pre = nn.LayerNorm(embed_dim)

        self.blocks = nn.ModuleList([
            _SAM3Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                window_size=0 if i in self.global_att_blocks else window_size,
                use_rope=use_rope,
            )
            for i in range(depth)
        ])

        if use_rope:
            self.register_buffer(
                "freqs_cis_window",
                _rope_2d(window_size, window_size, embed_dim // num_heads),
                persistent=False,
            )
        else:
            self.freqs_cis_window = None
        self._global_rope_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def _get_global_rope(self, Hp: int, Wp: int, device: torch.device) -> Optional[torch.Tensor]:
        if not self.use_rope:
            return None
        key = (Hp, Wp, str(device))
        fc = self._global_rope_cache.get(key)
        if fc is None:
            fc = _rope_2d(
                Wp,
                Hp,
                self.embed_dim // self.num_heads,
                scale_pos_x=self.pretrain_grid / Wp,
                scale_pos_y=self.pretrain_grid / Hp,
                device=device,
            )
            self._global_rope_cache[key] = fc
        return fc

    def _get_spatial_pos_embed(self, Hp: int, Wp: int) -> torch.Tensor:
        spatial_pos = self.pos_embed[:, 1:]
        old_size = self.pretrain_grid
        spatial_2d = spatial_pos.reshape(1, old_size, old_size, -1).permute(0, 3, 1, 2)
        tiles_h = Hp // old_size + 1
        tiles_w = Wp // old_size + 1
        tiled = spatial_2d.tile([1, 1, tiles_h, tiles_w])[:, :, :Hp, :Wp]
        return tiled.permute(0, 2, 3, 1).contiguous()

    def load_sam3_safetensors(self, weight_path: str) -> None:
        from safetensors import safe_open

        wp = Path(weight_path)
        if not wp.is_file():
            raise FileNotFoundError(f"SAM 3.1 weight file not found: {wp}")
        prefix = "detector.backbone.vision_backbone.trunk."
        state_dict = {}
        with safe_open(str(wp), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    state_dict[k[len(prefix):]] = f.get_tensor(k).float()
        if not state_dict:
            raise RuntimeError(f"No keys with prefix '{prefix}' found in {wp}")
        self.load_state_dict(state_dict, strict=True)

    def forward_intermediates(
        self,
        x: torch.Tensor,
        out_indices: Sequence[int] = (7, 15, 23, 31),
    ) -> List[torch.Tensor]:
        x = self.patch_embed(x)
        B, C, Hp, Wp = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x + self._get_spatial_pos_embed(Hp, Wp).to(dtype=x.dtype)
        x = self.ln_pre(x)

        freqs_win = self.freqs_cis_window
        freqs_glob = self._get_global_rope(Hp, Wp, x.device)
        out_set = set(out_indices)
        outputs: List[torch.Tensor] = []

        for idx, block in enumerate(self.blocks):
            fc = freqs_win if block.window_size > 0 else freqs_glob
            if self.grad_checkpointing and self.training:
                x = checkpoint(block, x, fc, use_reentrant=False)
            else:
                x = block(x, freqs_cis=fc)
            if idx in out_set:
                outputs.append(x.permute(0, 3, 1, 2).contiguous())

        return outputs
