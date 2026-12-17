"""GWTraceNet architecture (IEEE JSTARS):
  - Backbone: Pretrained DINOv2-Small (or DINOv3 / SAM / SAM 2 / SAM 3 / CLIP / Swin)
  - WEGA (Section IV-B): WaveletAxisAggregation (Haar DWT + 4 Axis Routers -> T'_4)
                         + StripGatedGlobalAttention (3x LN+MHSA + Strip-Gated FFN -> D_4)
  - PGCF (Section IV-C): PriorGuidedComplementaryFusion (PGP [FGE + BGS] + SA/CA + GC 7x7)
  - GCR  (Section IV-D): GatedContextRefinement (3x GatedConvBlock + LN) + ResidualBlock
  - High-res decoding (p1): Upsample + Concat + ConvBN + ResidualBlock -> Seg. Head
"""

from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov2 import DINOv2
from .modules import (
    Conv,
    ConvBN,
    ConvBNSiLU,
    GatedContextRefinement,
    PriorGuidedComplementaryFusion,
    ResidualBlock,
    StripGatedGlobalAttention,
    WaveletAxisAggregation,
)
from .sam3_backbone import SAM3ViTDetTrunk


def _resize_feature(x: torch.Tensor, size):
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _safe_torch_load(path: Path, weights_only: bool = True):
    try:
        return torch.load(path, map_location="cpu", weights_only=weights_only)
    except TypeError:
        return torch.load(path, map_location="cpu")


class AuxHead(nn.Module):
    """Auxiliary segmentation head on bottleneck feature D_4."""

    def __init__(self, in_channels: int = 128, num_classes: int = 2):
        super().__init__()
        self.conv = ConvBNSiLU(in_channels, in_channels)
        self.drop = nn.Dropout(0.1)
        self.conv_out = Conv(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        feat = self.drop(feat)
        return self.conv_out(feat)


class DINOv2Adapter(nn.Module):
    """DINOv2 encoder adapter with WEGA Stage 1 (Wavelet-Axis Aggregation)."""

    def __init__(
        self,
        encoder_size: str = "small",
        pretrained: bool = True,
        weight_path: str = "./model_weights/dinov2_small.pth",
        use_wega: bool = True,
        wega_use_waa: bool = True,
        wega_use_dwt: bool = True,
        wega_use_axis: bool = True,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.encoder_size = encoder_size
        self.use_wega = use_wega and wega_use_waa
        self.intermediate_layer_idx = {
            "small": [2, 5, 8, 11],
            "base": [2, 5, 8, 11],
            "large": [4, 11, 17, 23],
            "giant": [9, 19, 29, 39],
        }
        self.embed_dims = {
            "small": 384,
            "base": 768,
            "large": 1024,
            "giant": 1536,
        }
        out_channels = [48, 96, 192, 384]
        embed_dim = self.embed_dims[encoder_size]

        self.backbone = DINOv2(model_name=encoder_size, drop_path_rate=drop_path_rate)
        if pretrained and weight_path:
            weight_file = Path(weight_path)
            if not weight_file.is_file():
                raise FileNotFoundError(
                    f"DINOv2 weights not found: {weight_file}. "
                    "Set GWTraceNet(pretrained=False) or provide dinov2_weight_path."
                )
            self.backbone.load_state_dict(_safe_torch_load(weight_file, weights_only=True))

        self.wega_agg = (
            WaveletAxisAggregation(
                embed_dim,
                num_branches=4,
                use_dwt=wega_use_dwt,
                use_axis=wega_use_axis,
            )
            if self.use_wega
            else None
        )
        self.projects = nn.ModuleList([
            nn.Conv2d(embed_dim, out_channel, kernel_size=1, stride=1, padding=0)
            for out_channel in out_channels
        ])

    def forward(self, x: torch.Tensor):
        features = list(
            self.backbone.get_intermediate_layers(
                x,
                self.intermediate_layer_idx[self.encoder_size],
                reshape=True,
            )
        )
        if self.wega_agg is not None:
            features = self.wega_agg(features)

        patch_h, patch_w = features[0].shape[-2:]
        target_sizes = [
            (patch_h * 4, patch_w * 4),
            (patch_h * 2, patch_w * 2),
            (patch_h, patch_w),
            (max(patch_h // 2, 1), max(patch_w // 2, 1)),
        ]
        return [
            _resize_feature(project(feature), target_sizes[i])
            for i, (project, feature) in enumerate(zip(self.projects, features))
        ]


class TimmAdapter(nn.Module):
    """Generic timm encoder adapter (e.g., SAM / CLIP / Swin)."""

    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        out_channels=(48, 96, 192, 384),
        img_size: int = 512,
    ):
        super().__init__()
        self.img_size = img_size
        create_kwargs = dict(features_only=True, out_indices=(0, 1, 2, 3), pretrained=pretrained)
        if img_size is not None:
            create_kwargs["img_size"] = img_size

        self.backbone = None
        for optional_kwargs in (dict(output_stride=32), dict(dynamic_img_size=True), {}):
            try:
                self.backbone = timm.create_model(model_name, **create_kwargs, **optional_kwargs)
                break
            except TypeError:
                self.backbone = None
        if self.backbone is None:
            self.backbone = timm.create_model(model_name, **create_kwargs)

        encoder_channels = self.backbone.feature_info.channels()[:4]
        self.encoder_channels = encoder_channels
        self.projects = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, kernel_size=1)
            for in_ch, out_ch in zip(encoder_channels, out_channels)
        ])

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        backbone_x = (
            F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            if self.img_size is not None and x.shape[-2:] != (self.img_size, self.img_size)
            else x
        )
        features = self.backbone(backbone_x)[:4]
        target_sizes = [
            (max(h // 4, 1), max(w // 4, 1)),
            (max(h // 8, 1), max(w // 8, 1)),
            (max(h // 16, 1), max(w // 16, 1)),
            (max(h // 32, 1), max(w // 32, 1)),
        ]
        outs = []
        for i, feature in enumerate(features):
            if feature.ndim == 3:
                b, n, c = feature.shape
                side = int(n ** 0.5)
                feature = feature[:, : side * side].transpose(1, 2).reshape(b, c, side, side)
            elif (
                feature.ndim == 4
                and feature.shape[1] != self.encoder_channels[i]
                and feature.shape[-1] == self.encoder_channels[i]
            ):
                feature = feature.permute(0, 3, 1, 2).contiguous()
            outs.append(_resize_feature(self.projects[i](feature), target_sizes[i]))
        return outs


class DINOv3Adapter(nn.Module):
    """DINOv3 ViT encoder adapter with Meta-to-timm checkpoint mapping and WEGA Stage 1."""

    def __init__(
        self,
        model_name: str = "vit_small_patch16_dinov3_qkvb.lvd1689m",
        pretrained: bool = True,
        weight_path: str = "./model_weights/dinov3_vits16_pretrain.pth",
        out_channels=(48, 96, 192, 384),
        img_size: int = 512,
        out_indices=None,
        use_wega: bool = True,
        wega_use_waa: bool = True,
        wega_use_dwt: bool = True,
        wega_use_axis: bool = True,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.img_size = img_size
        self.use_wega = use_wega and wega_use_waa
        if out_indices is None:
            out_indices = (5, 11, 17, 23) if ("large" in model_name or "huge" in model_name) else (2, 5, 8, 11)
        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            features_only=True,
            out_indices=out_indices,
            img_size=img_size,
            dynamic_img_size=True,
        )
        if pretrained:
            wp = Path(weight_path)
            if not wp.is_file():
                raise FileNotFoundError(f"DINOv3 weight file not found: {wp}")
            ckpt = _safe_torch_load(wp, weights_only=False)
            if isinstance(ckpt, dict) and "model" in ckpt:
                ckpt = ckpt["model"]
            model_keys = set(self.backbone.model.state_dict().keys())
            mapped = {}
            for k, v in ckpt.items():
                if k in ("mask_token", "local_cls_norm.weight", "local_cls_norm.bias", "rope_embed.periods") or k.endswith(".qkv.bias_mask"):
                    continue
                if k.endswith(".attn.qkv.bias"):
                    d = v.shape[0] // 3
                    prefix = k[: -len("qkv.bias")]
                    mapped[prefix + "q_bias"] = v[:d]
                    mapped[prefix + "v_bias"] = v[2 * d :]
                    continue
                nk = "reg_token" if k == "storage_tokens" else k
                nk = nk.replace(".ls1.gamma", ".gamma_1").replace(".ls2.gamma", ".gamma_2")
                if nk in model_keys:
                    mapped[nk] = v
            res = self.backbone.model.load_state_dict(mapped, strict=False)
            if res.missing_keys or res.unexpected_keys:
                raise RuntimeError(
                    f"DINOv3 weight mismatch: missing={res.missing_keys[:6]}, unexpected={res.unexpected_keys[:6]}"
                )
        if grad_checkpointing and hasattr(self.backbone.model, "set_grad_checkpointing"):
            self.backbone.model.set_grad_checkpointing(True)

        embed_dim = self.backbone.feature_info.channels()[0]
        self.wega_agg = (
            WaveletAxisAggregation(
                embed_dim,
                num_branches=4,
                use_dwt=wega_use_dwt,
                use_axis=wega_use_axis,
            )
            if self.use_wega
            else None
        )
        self.projects = nn.ModuleList([
            nn.Conv2d(embed_dim, out_ch, kernel_size=1, stride=1, padding=0)
            for out_ch in out_channels
        ])

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        backbone_x = (
            F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            if x.shape[-2:] != (self.img_size, self.img_size)
            else x
        )
        features = list(self.backbone(backbone_x))
        if self.wega_agg is not None:
            features = self.wega_agg(features)
        target_sizes = [
            (max(h // 4, 1), max(w // 4, 1)),
            (max(h // 8, 1), max(w // 8, 1)),
            (max(h // 16, 1), max(w // 16, 1)),
            (max(h // 32, 1), max(w // 32, 1)),
        ]
        return [
            _resize_feature(project(feature), target_sizes[i])
            for i, (project, feature) in enumerate(zip(self.projects, features))
        ]


class SAM2Adapter(nn.Module):
    """SAM 2.1 Hiera-Small encoder adapter loading Meta .pt weights into timm HieraDet."""

    def __init__(
        self,
        model_name: str = "sam2_hiera_small.fb_r896_2pt1",
        pretrained: bool = True,
        weight_path: str = "./model_weights/sam2.1_hiera_small.pt",
        out_channels=(48, 96, 192, 384),
        img_size: int = 512,
    ):
        super().__init__()
        self.img_size = img_size
        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        if pretrained:
            wp = Path(weight_path)
            if not wp.is_file():
                raise FileNotFoundError(f"SAM 2 weight file not found: {wp}")
            ckpt = _safe_torch_load(wp, weights_only=False)
            if isinstance(ckpt, dict) and "model" in ckpt:
                ckpt = ckpt["model"]
            mapped = {}
            for k, v in ckpt.items():
                if not k.startswith("image_encoder.trunk."):
                    continue
                nk = k[len("image_encoder.trunk.") :]
                nk = nk.replace(".mlp.layers.0.", ".mlp.fc1.").replace(".mlp.layers.1.", ".mlp.fc2.")
                mapped[nk] = v
            res = self.backbone.model.load_state_dict(mapped, strict=False)
            if res.missing_keys or res.unexpected_keys:
                raise RuntimeError(
                    f"SAM 2 weight mismatch: missing={res.missing_keys[:6]}, unexpected={res.unexpected_keys[:6]}"
                )

        encoder_channels = self.backbone.feature_info.channels()[:4]
        self.encoder_channels = encoder_channels
        self.projects = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, kernel_size=1)
            for in_ch, out_ch in zip(encoder_channels, out_channels)
        ])

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        backbone_x = (
            F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            if x.shape[-2:] != (self.img_size, self.img_size)
            else x
        )
        features = self.backbone(backbone_x)[:4]
        target_sizes = [
            (max(h // 4, 1), max(w // 4, 1)),
            (max(h // 8, 1), max(w // 8, 1)),
            (max(h // 16, 1), max(w // 16, 1)),
            (max(h // 32, 1), max(w // 32, 1)),
        ]
        return [
            _resize_feature(project(feature), target_sizes[i])
            for i, (project, feature) in enumerate(zip(self.projects, features))
        ]


class SAM3Adapter(nn.Module):
    """SAM 3 / SAM 3.1 Perception Encoder ViTDet adapter with WEGA Stage 1."""

    def __init__(
        self,
        pretrained: bool = True,
        weight_path: str = "./model_weights/sam3.1_multiplex_fp16.safetensors",
        out_channels=(48, 96, 192, 384),
        img_size: int = 504,
        out_indices=(7, 15, 23, 31),
        use_wega: bool = True,
        wega_use_waa: bool = True,
        wega_use_dwt: bool = True,
        wega_use_axis: bool = True,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        self.patch_size = 14
        self.img_size = (img_size // self.patch_size) * self.patch_size
        self.out_indices = tuple(out_indices)
        self.use_wega = use_wega and wega_use_waa

        self.backbone = SAM3ViTDetTrunk(
            img_size=self.img_size,
            patch_size=self.patch_size,
            embed_dim=1024,
            depth=32,
            num_heads=16,
            mlp_ratio=4.625,
            qkv_bias=True,
            window_size=24,
            global_att_blocks=(7, 15, 23, 31),
            use_rope=True,
            pretrain_img_size=336,
            grad_checkpointing=grad_checkpointing,
        )
        if pretrained:
            self.backbone.load_sam3_safetensors(weight_path)

        embed_dim = 1024
        self.wega_agg = (
            WaveletAxisAggregation(
                embed_dim,
                num_branches=4,
                use_dwt=wega_use_dwt,
                use_axis=wega_use_axis,
            )
            if self.use_wega
            else None
        )
        self.projects = nn.ModuleList([
            nn.Conv2d(embed_dim, out_ch, kernel_size=1, stride=1, padding=0)
            for out_ch in out_channels
        ])

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        backbone_x = (
            F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            if x.shape[-2:] != (self.img_size, self.img_size)
            else x
        )
        features = self.backbone.forward_intermediates(backbone_x, out_indices=self.out_indices)
        if self.wega_agg is not None:
            features = self.wega_agg(features)
        target_sizes = [
            (max(h // 4, 1), max(w // 4, 1)),
            (max(h // 8, 1), max(w // 8, 1)),
            (max(h // 16, 1), max(w // 16, 1)),
            (max(h // 32, 1), max(w // 32, 1)),
        ]
        return [
            _resize_feature(project(feature), target_sizes[i])
            for i, (project, feature) in enumerate(zip(self.projects, features))
        ]


class DecoderStage(nn.Module):
    """Progressive decoder stage: Upsample -> PGCF -> GCR -> ResidualBlock."""

    def __init__(
        self,
        in_channels: int = 128,
        decode_channels: int = 128,
        depth: int = 3,
        use_pgcf: bool = True,
        use_gcr: bool = True,
        pgcf_use_pgp: bool = True,
        pgcf_use_fge: bool = True,
        pgcf_use_bgs: bool = True,
    ):
        super().__init__()
        self.use_pgcf = use_pgcf
        self.use_gcr = use_gcr
        self.pre_conv = ConvBN(in_channels, decode_channels, kernel_size=1)
        self.fusion = (
            PriorGuidedComplementaryFusion(
                decode_channels,
                use_pgp=pgcf_use_pgp,
                use_fge=pgcf_use_fge,
                use_bgs=pgcf_use_bgs,
            )
            if use_pgcf
            else None
        )
        self.gcr = (
            GatedContextRefinement(dim=decode_channels, depth=depth)
            if use_gcr
            else None
        )
        self.post_conv = ResidualBlock(decode_channels, decode_channels)

    def forward(self, x: torch.Tensor, res: torch.Tensor, return_prior: bool = False):
        x = F.interpolate(x, size=res.shape[-2:], mode="bilinear", align_corners=False)
        res = self.pre_conv(res)
        prior_logit = None
        if self.fusion is not None:
            if return_prior:
                x, prior_logit = self.fusion(x, res, return_prior=True)
            else:
                x = self.fusion(x, res)
        else:
            x = x + res
        if self.gcr is not None:
            x = self.gcr(x)
        x = self.post_conv(x)
        if return_prior:
            return x, prior_logit
        return x


class HighResDecodeStage(nn.Module):
    """High-resolution stage (D_2 + E_1 -> D_1): Upsample + Concat + ConvBN + ResidualBlock."""

    def __init__(self, in_channels: int = 48, decode_channels: int = 128):
        super().__init__()
        self.pre_conv = ConvBN(in_channels, decode_channels, kernel_size=1)
        self.conv_f = ConvBN(decode_channels * 2, decode_channels, kernel_size=1)
        self.post_conv = ResidualBlock(decode_channels, decode_channels, if_downsample=True)

    def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=res.shape[-2:], mode="bilinear", align_corners=False)
        res = self.pre_conv(res)
        x = self.conv_f(torch.cat([x, res], dim=1))
        return self.post_conv(x)


class Decoder(nn.Module):
    """GWTraceNet Decoder: WEGA Global Attention -> p3/p2 (PGCF + GCR) -> p1 -> Seg. Head."""

    def __init__(
        self,
        encoder_channels,
        decode_channels: int,
        num_classes: int,
        depth: int = 3,
        dropout: float = 0.1,
        use_wega: bool = True,
        use_pgcf: bool = True,
        use_gcr: bool = True,
        supervise_priors: bool = True,
        wega_use_sgga: bool = True,
        wega_ffn_type: str = "strip_gated",
        pgcf_use_pgp: bool = True,
        pgcf_use_fge: bool = True,
        pgcf_use_bgs: bool = True,
    ):
        super().__init__()
        self.supervise_priors = supervise_priors and use_pgcf and pgcf_use_pgp
        self.pre_conv = ConvBN(encoder_channels[-1], decode_channels, kernel_size=1)

        self.global_attention = (
            StripGatedGlobalAttention(
                d_model=decode_channels,
                nhead=8,
                num_layers=3,
                mlp_ratio=2.5,
                dropout=dropout,
                ffn_type=wega_ffn_type,
            )
            if (use_wega and wega_use_sgga)
            else nn.Identity()
        )

        self.p3 = DecoderStage(
            encoder_channels[-2],
            decode_channels,
            depth=depth,
            use_pgcf=use_pgcf,
            use_gcr=use_gcr,
            pgcf_use_pgp=pgcf_use_pgp,
            pgcf_use_fge=pgcf_use_fge,
            pgcf_use_bgs=pgcf_use_bgs,
        )
        self.p2 = DecoderStage(
            encoder_channels[-3],
            decode_channels,
            depth=depth,
            use_pgcf=use_pgcf,
            use_gcr=use_gcr,
            pgcf_use_pgp=pgcf_use_pgp,
            pgcf_use_fge=pgcf_use_fge,
            pgcf_use_bgs=pgcf_use_bgs,
        )
        self.p1 = HighResDecodeStage(encoder_channels[-4], decode_channels)

        self.aux_head = AuxHead(decode_channels, num_classes)
        self.segmentation_head = nn.Sequential(
            ConvBNSiLU(decode_channels, decode_channels),
            nn.Dropout2d(p=dropout, inplace=True),
            Conv(decode_channels, num_classes, kernel_size=1),
        )

    def forward(self, res1, res2, res3, res4, h: int, w: int):
        x = self.pre_conv(res4)
        x = self.global_attention(x)
        if self.training:
            ah_global = self.aux_head(x)

        sup_p = self.training and self.supervise_priors
        if sup_p:
            x, prior_p3 = self.p3(x, res3, return_prior=True)
            x, prior_p2 = self.p2(x, res2, return_prior=True)
        else:
            x = self.p3(x, res3)
            x = self.p2(x, res2)

        x = self.p1(x, res1)
        x = self.segmentation_head(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)

        if self.training:
            if sup_p:
                return x, ah_global, prior_p3, prior_p2
            return x, ah_global
        return x


class GWTraceNet(nn.Module):
    """GWTraceNet: DINOv2-Small + WEGA + PGCF + GCR for Great Wall trace segmentation."""

    def __init__(
        self,
        decode_channels: int = 128,
        backbone_name: str = None,
        pretrained: bool = True,
        num_classes: int = 2,
        depth: int = 3,
        backbone_type: str = "dinov2",
        dinov2_size: str = "small",
        dinov2_weight_path: str = "./model_weights/dinov2_small.pth",
        backbone_weight_path: str = None,
        backbone_grad_ckpt: bool = True,
        backbone_img_size: int = 512,
        backbone_drop_path: float = 0.0,
        use_wega: bool = True,
        use_pgcf: bool = True,
        use_gcr: bool = True,
        supervise_priors: bool = True,
        wega_use_waa: bool = True,
        wega_use_sgga: bool = True,
        wega_use_dwt: bool = True,
        wega_use_axis: bool = True,
        wega_ffn_type: str = "strip_gated",
        pgcf_use_pgp: bool = True,
        pgcf_use_fge: bool = True,
        pgcf_use_bgs: bool = True,
    ):
        super().__init__()
        encoder_channels = [48, 96, 192, 384]
        if backbone_type == "dinov2":
            self.backbone = DINOv2Adapter(
                encoder_size=dinov2_size,
                pretrained=pretrained,
                weight_path=dinov2_weight_path,
                use_wega=use_wega,
                wega_use_waa=wega_use_waa,
                wega_use_dwt=wega_use_dwt,
                wega_use_axis=wega_use_axis,
                drop_path_rate=backbone_drop_path,
            )
        elif backbone_type == "dinov3":
            self.backbone = DINOv3Adapter(
                model_name=backbone_name or "vit_small_patch16_dinov3_qkvb.lvd1689m",
                pretrained=pretrained,
                weight_path=backbone_weight_path or "./model_weights/dinov3_vits16_pretrain.pth",
                img_size=backbone_img_size,
                use_wega=use_wega,
                wega_use_waa=wega_use_waa,
                wega_use_dwt=wega_use_dwt,
                wega_use_axis=wega_use_axis,
                grad_checkpointing=backbone_grad_ckpt,
            )
        elif backbone_type == "sam2":
            self.backbone = SAM2Adapter(
                model_name=backbone_name or "sam2_hiera_small.fb_r896_2pt1",
                pretrained=pretrained,
                weight_path=backbone_weight_path or "./model_weights/sam2.1_hiera_small.pt",
                img_size=backbone_img_size,
            )
        elif backbone_type == "sam3":
            self.backbone = SAM3Adapter(
                pretrained=pretrained,
                weight_path=backbone_weight_path or "./model_weights/sam3.1_multiplex_fp16.safetensors",
                img_size=backbone_img_size,
                use_wega=use_wega,
                wega_use_waa=wega_use_waa,
                wega_use_dwt=wega_use_dwt,
                wega_use_axis=wega_use_axis,
                grad_checkpointing=backbone_grad_ckpt,
            )
        else:
            timm_backbones = {
                "sam": backbone_name or "samvit_base_patch16.sa1b",
                "clip": backbone_name or "vit_base_patch16_clip_224.openai",
                "swin": backbone_name or "swin_small_patch4_window7_224.ms_in22k_ft_in1k",
            }
            if backbone_type not in timm_backbones:
                raise ValueError(f"Unsupported backbone_type: {backbone_type}")
            self.backbone = TimmAdapter(
                timm_backbones[backbone_type],
                pretrained=pretrained,
                img_size=backbone_img_size,
            )

        self.decoder = Decoder(
            encoder_channels=encoder_channels,
            decode_channels=decode_channels,
            num_classes=num_classes,
            depth=depth,
            use_wega=use_wega,
            use_pgcf=use_pgcf,
            use_gcr=use_gcr,
            supervise_priors=supervise_priors,
            wega_use_sgga=wega_use_sgga,
            wega_ffn_type=wega_ffn_type,
            pgcf_use_pgp=pgcf_use_pgp,
            pgcf_use_fge=pgcf_use_fge,
            pgcf_use_bgs=pgcf_use_bgs,
        )

    def forward(self, x: torch.Tensor):
        _, _, h, w = x.shape
        res1, res2, res3, res4 = self.backbone(x)
        out = self.decoder(res1, res2, res3, res4, h, w)
        if self.training:
            return list(out)
        return out
