"""SevFuse semantic segmentation model.

The reported lightweight configuration uses an MSCAN-L encoder, a FiLM-
conditioned feature pyramid, and auxiliary segmentation heads. The model also
contains optional attention and an auxiliary ordinal branch; no independent
severity-grading performance is claimed by the segmentation study.
"""

import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm import create_model
import torchvision

# SegNeXt source and MSCAN-L weights can be located through environment
# variables; defaults work when SegNeXt is checked out beside this project.
_SEGNEXT_DIR = Path(os.environ.get(
    'SEGNEXT_ROOT', Path(__file__).resolve().parents[2] / 'SegNeXt'))
MSCAN_CHECKPOINT = Path(os.environ.get(
    'MSCAN_CHECKPOINT', _SEGNEXT_DIR / 'pretrained' / 'mscan_l.pth'))


def load_mscan_l(pretrained=True):
    """MSCAN-L backbone (stages 64/128/320/512 @ /4//8//16//32).

    Loads MSCAN from mmseg.models.backbones.mscan inside the local SegNeXt repo.
    The pretrained .pth is an MMCV-style checkpoint loaded with strict=True.
    """
    segnext_dir = str(_SEGNEXT_DIR)
    if os.path.isdir(segnext_dir) and segnext_dir not in sys.path:
        sys.path.insert(0, segnext_dir)
    try:
        from mmseg.models.backbones.mscan import MSCAN
    except ImportError as e:
        raise ImportError(
            f'Could not import MSCAN backbone from {_SEGNEXT_DIR / "mmseg"}. '
            'Ensure the SegNeXt repo is at that path and mmseg is installed.'
        ) from e

    # MSCAN-L config matching the SegNeXt paper / local_configs
    backbone = MSCAN(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.3,
        depths=[3, 5, 27, 3],
        norm_cfg=dict(type='BN', requires_grad=True),
    )

    if pretrained:
        if not MSCAN_CHECKPOINT.is_file():
            raise FileNotFoundError(
                f'MSCAN-L weights not found at {MSCAN_CHECKPOINT}. '
                f'Place mscan_l.pth in {MSCAN_CHECKPOINT.parent}.'
            )
        ckpt = torch.load(MSCAN_CHECKPOINT, map_location='cpu')
        sd = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        # Remap checkpoint keys:
        # 1. Drop ImageNet classification head ('head.*')
        # 2. Fix DWConv module nesting: '.mlp.dwconv.*' -> '.mlp.dwconv.dwconv.*'
        new_sd = {}
        for k, v in sd.items():
            if k.startswith('head.'):
                continue
            new_k = k.replace('.mlp.dwconv.weight', '.mlp.dwconv.dwconv.weight')
            new_k = new_k.replace('.mlp.dwconv.bias', '.mlp.dwconv.dwconv.bias')
            new_sd[new_k] = v
        backbone.load_state_dict(new_sd, strict=True)
    return backbone

class MSCANBackbone(nn.Module):
    """Wrapper for MSCAN-L to return intermediate features."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = load_mscan_l(pretrained)
        self.channels = [64, 128, 320, 512]  # /4, /8, /16, /32
    
    def forward(self, x):
        return self.backbone(x)


def load_convnextv2_base(pretrained=True):
    """Load ConvNeXt-V2-Base from timm."""
    model = create_model('convnextv2_base.fcmae_ft_in22k_in1k', 
                         pretrained=pretrained, 
                         features_only=True,
                         out_indices=(0, 1, 2, 3))
    return model


class ConvNeXtV2Backbone(nn.Module):
    """Wrapper for ConvNeXt-V2 to return intermediate features."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = load_convnextv2_base(pretrained)
        self.channels = [128, 256, 512, 1024]  # /4, /8, /16, /32
    
    def forward(self, x):
        return self.backbone(x)
# ==============================================================================
# FiLM (Feature-wise Linear Modulation) for severity conditioning
# ==============================================================================
class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: gamma * x + beta, where gamma, beta come from severity embedding."""
    
    def __init__(self, num_features, embed_dim=256):
        super().__init__()
        self.gamma = nn.Linear(embed_dim, num_features)
        self.beta = nn.Linear(embed_dim, num_features)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)     # identity init: gamma=0 -> x * (1+0) = x
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)
    
    def forward(self, x, sev_embed):
        gamma = self.gamma(sev_embed).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(sev_embed).unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta
# ==============================================================================
# Lesion-Aware Adaptive Attention (LAAA) with deformable conv
# ==============================================================================
class DeformableConv2d(nn.Module):
    """Deformable Convolution v2 wrapper using torchvision's implementation."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.offset_conv = nn.Conv2d(
            in_channels, 2 * kernel_size * kernel_size, 
            kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.modulator_conv = nn.Conv2d(
            in_channels, kernel_size * kernel_size,
            kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.deform_conv = torchvision.ops.DeformConv2d(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=groups
        )
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        nn.init.zeros_(self.modulator_conv.weight)
        nn.init.zeros_(self.modulator_conv.bias)
    
    def forward(self, x):
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        return self.deform_conv(x, offset, modulator)


class LesionAwareAdaptiveAttention(nn.Module):
    """Lesion-Aware Adaptive Attention (LAAA) with deformable spatial receptive fields."""
    
    def __init__(self, channels, embed_dim=256, num_heads=4, reduction=16):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.sev_to_qkv = nn.Linear(embed_dim, channels * 3)
        self.deform_conv = DeformableConv2d(channels, channels, kernel_size=3)
        
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )
        
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
        
        self.proj = nn.Conv2d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)
    
    def forward(self, x, sev_embed):
        B, C, H, W = x.shape
        qkv = self.sev_to_qkv(sev_embed).view(B, 3, C, 1, 1)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        x_deform = self.deform_conv(x)
        ca = self.channel_att(x_deform)
        x_att = x_deform * ca
        
        avg_out = torch.mean(x_att, dim=1, keepdim=True)
        max_out, _ = torch.max(x_att, dim=1, keepdim=True)
        sa = self.spatial_att(torch.cat([avg_out, max_out], dim=1))
        x_att = x_att * sa
        
        out = self.proj(x_att) + x
        out = out.permute(0, 2, 3, 1)
        out = self.norm(out)
        out = out.permute(0, 3, 1, 2)
        return out


# ==============================================================================
# Severity Encoder: Global pool -> MLP -> ordinal logits -> embedding
# ==============================================================================
class SeverityEncoder(nn.Module):
    """Encodes bottleneck features into severity logits and a dense severity embedding."""
    
    def __init__(self, in_channels, embed_dim=256, num_thresholds=5, hidden_dim=512):
        super().__init__()
        self.num_thresholds = num_thresholds
        self.embed_dim = embed_dim
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        
        self.ordinal_head = nn.Linear(hidden_dim, num_thresholds)
        self.embed_proj = nn.Linear(hidden_dim, embed_dim)
    
    def forward(self, x):
        B, C, H, W = x.shape
        feat = self.global_pool(x).view(B, C)
        feat = self.mlp(feat)
        
        sev_logits = self.ordinal_head(feat)
        sev_embed = self.embed_proj(feat)
        
        return sev_logits, sev_embed
# ==============================================================================
# Severity-Conditioned FPN Decoder Block
# ==============================================================================
class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class SevFuseDecoderBlock(nn.Module):
    """Single decoder block in the SevFuse FPN."""
    
    def __init__(self, in_channels, skip_channels, out_channels, embed_dim=256, drop_path=0.1, use_laaa=True):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        
        fused_channels = in_channels // 2 + skip_channels
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(fused_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
        self.film = FiLMLayer(out_channels, embed_dim)
        self.use_laaa = use_laaa
        if use_laaa:
            self.laaa = LesionAwareAdaptiveAttention(out_channels, embed_dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
    
    def forward(self, x, skip, sev_embed):
        x = self.up(x)
        
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        if diffY != 0 or diffX != 0:
            x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                          diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([skip, x], dim=1)
        x = self.fuse_conv(x)
        x = self.film(x, sev_embed)
        if self.use_laaa:
            x = self.laaa(x, sev_embed)
        x = self.drop_path(x)
        return x
# ==============================================================================
# Main SevFuse Model
# ==============================================================================
class SevFuse(nn.Module):
    """SevFuse: Severity-Conditioned Feature Pyramid Network"""
    
    def __init__(self, num_classes=10, pretrained=True, embed_dim=256, backbone='mscan_l', light=False, severity_thresholds=5):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.backbone_name = backbone
        self.light = light
        use_laaa = not light
        
        # Encoder selection
        if backbone == 'mscan_l':
            self.encoder = MSCANBackbone(pretrained=pretrained)
            c1, c2, c3, c4 = self.encoder.channels  # 64, 128, 320, 512
            if light:
                # Compact decoder used for the reported SevFuse run.
                decoder_channels = [256, 128, 64, 32]
            else:
                # Wider decoder retained for experiments outside the reported run.
                decoder_channels = [768, 480, 192, 96]
        elif backbone == 'convnextv2_base':
            self.encoder = ConvNeXtV2Backbone(pretrained=pretrained)
            c1, c2, c3, c4 = self.encoder.channels  # 128, 256, 512, 1024
            decoder_channels = [1024, 512, 256, 128]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Bottleneck processing
        self.bottleneck_conv = nn.Sequential(
            nn.Conv2d(c4, c4, 3, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
        )
        
        # Severity Encoder (takes bottleneck features)
        self.severity_encoder = SeverityEncoder(c4, embed_dim=embed_dim, num_thresholds=severity_thresholds)
        
        # SevFuse FPN Decoder with configurable channels and staged drop_path
        # Higher drop_path for deeper/higher-capacity layers
        self.dec4 = SevFuseDecoderBlock(c4, c3, decoder_channels[0], embed_dim, drop_path=0.2, use_laaa=use_laaa)
        self.dec3 = SevFuseDecoderBlock(decoder_channels[0], c2, decoder_channels[1], embed_dim, drop_path=0.15, use_laaa=use_laaa)
        self.dec2 = SevFuseDecoderBlock(decoder_channels[1], c1, decoder_channels[2], embed_dim, drop_path=0.1, use_laaa=use_laaa)
        self.dec1 = SevFuseDecoderBlock(decoder_channels[2], c1, decoder_channels[3], embed_dim, drop_path=0.05, use_laaa=use_laaa)
        
        # Final upsampling to full resolution
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(decoder_channels[3], 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        # Segmentation head
        self.seg_head = nn.Conv2d(32, num_classes, kernel_size=1)
        
        # Auxiliary segmentation heads for deep supervision (4 scales)
        self.aux_head4 = nn.Conv2d(decoder_channels[0], num_classes, kernel_size=1)
        self.aux_head3 = nn.Conv2d(decoder_channels[1], num_classes, kernel_size=1)
        self.aux_head2 = nn.Conv2d(decoder_channels[2], num_classes, kernel_size=1)
        self.aux_head1 = nn.Conv2d(decoder_channels[3], num_classes, kernel_size=1)
        
        # Boundary head (auxiliary)
        self.boundary_head = nn.Conv2d(decoder_channels[2], 1, kernel_size=1)
    
    def forward(self, x):
        B, _, H, W = x.shape
        
        # Encoder forward
        s1, s2, s3, s4 = self.encoder(x)  # /4, /8, /16, /32
        
        # Bottleneck
        b = self.bottleneck_conv(s4)
        
        # Severity encoding
        sev_logits, sev_embed = self.severity_encoder(b)
        
        # SevFuse FPN Decoder
        d4 = self.dec4(b, s3, sev_embed)
        d3 = self.dec3(d4, s2, sev_embed)
        d2 = self.dec2(d3, s1, sev_embed)
        d1 = self.dec1(d2, s1, sev_embed)
        
        # Final upsampling
        y = self.final_up(d1)
        
        # Main segmentation output
        seg_out = self.seg_head(y)
        seg_out = F.interpolate(seg_out, size=(H, W), mode='bilinear', align_corners=False)
        
        # Auxiliary outputs (deep supervision) - 4 scales
        aux4 = F.interpolate(self.aux_head4(d4), size=(H, W), mode='bilinear', align_corners=False)
        aux3 = F.interpolate(self.aux_head3(d3), size=(H, W), mode='bilinear', align_corners=False)
        aux2 = F.interpolate(self.aux_head2(d2), size=(H, W), mode='bilinear', align_corners=False)
        aux1 = F.interpolate(self.aux_head1(d1), size=(H, W), mode='bilinear', align_corners=False)
        
        # Boundary output
        bnd = F.interpolate(self.boundary_head(d2), size=(H, W), mode='bilinear', align_corners=False)
        
        return seg_out, sev_logits, [aux4, aux3, aux2, aux1], bnd


# ==============================================================================
# Factory function
# ==============================================================================
def get_sevfuse_model(num_classes=10, pretrained=True, embed_dim=256, backbone='mscan_l', light=False, severity_thresholds=5):
    """Factory function for SevFuse model."""
    return SevFuse(num_classes=num_classes, pretrained=pretrained, embed_dim=embed_dim, backbone=backbone, light=light, severity_thresholds=severity_thresholds)


if __name__ == "__main__":
    # Test with MSCAN-L
    model = get_sevfuse_model(num_classes=10, pretrained=False, backbone='mscan_l')
    x = torch.randn(1, 3, 512, 512)
    with torch.no_grad():
        seg, sev_logits, aux, bnd = model(x)
    print(f"Input: {x.shape}")
    print(f"Segmentation: {seg.shape}")
    print(f"Severity logits: {sev_logits.shape}")
    print(f"Aux heads: {[a.shape for a in aux]}")
    print(f"Boundary: {bnd.shape}")
    print(f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
