"""RTPolicy's vision tower: DINOv3 ConvNeXt -> multi-view fusion -> ResNet adapter.

Copied from RTPolicy (https://github.com/D-Robotics-AI-Lab/RTPolicy, commit 2a090e5, Apache-2.0):
`MultiViewFuser` from `emvis/mv_fuser.py`, `ResNetAdapter` and its blocks from `emvis/adapter.py`,
`MyLayerNorm` from `emvis/layers/norm.py`, and the resize-and-crop of `emvis/utils/load_fn.py`. The
modules keep their names and parameter layout. `RTPolicyVisionEncoder` replaces `EmVisRM` and
`VisualEncoder`, which go through the package's transformers-4 model classes, with the same steps.
Changes: `ResNetAdapter.forward` takes the patch grid size instead of patch positions, the unused
pixel-shuffle and group-norm options are left out, and the DINOv3 image processor is replaced by
its only active step, ImageNet normalization.
"""

from collections import OrderedDict
from collections.abc import Callable

import torch
import torchvision.transforms.functional as TF  # noqa: N812
from torch import Tensor, nn
from torch.nn import GELU as ActFunc  # noqa: N811
from torchvision.transforms import InterpolationMode
from transformers import DINOv3ConvNextModel

# DINOv3 ConvNeXt downsamples by 32: stride-4 stem, then three stride-2 stages.
PATCH_SIZE = 32
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MyLayerNorm(nn.Module):
    """LayerNorm over the channels of a (B, C, H, W) map."""

    def __init__(self, dim: int) -> None:
        """LayerNorm over `dim` channels."""
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor) -> Tensor:
        """Normalize every pixel's channels."""
        x = x.permute((0, 2, 3, 1))
        x = self.norm(x)
        return x.permute((0, 3, 1, 2))


class AdaptivePatchMerging(nn.Module):
    """Adaptive average pool to the target grid, then a linear projection."""

    def __init__(self, dim_in: int, dim_out: int, use_max_pool: bool = False, bias: bool = True) -> None:
        """Average (or max) pooling and a `dim_in` -> `dim_out` projection."""
        super().__init__()
        self.adapter = nn.AdaptiveMaxPool2d if use_max_pool else nn.AdaptiveAvgPool2d
        self.proj = nn.Linear(dim_in, dim_out, bias=bias)
        self.drop = nn.Dropout(0.0)

    def forward(self, x: Tensor, shape_out: tuple[int, int]) -> Tensor:
        """(N, C_in, H, W) -> (N, *shape_out, C_out)."""
        x = self.adapter(shape_out)(x)  # [N, C_in, H'', W'']
        x = x.permute(0, 2, 3, 1)  # [N, H'', W'', C_in]
        return self.drop(self.proj(x))  # [N, H'', W'', C_out]


class ResBlock(nn.Module):
    """3x3 conv residual block with a strided 1x1 shortcut."""

    def __init__(self, dim_in: int, dim_out: int, stride: int = 2) -> None:
        """`stride` 2 halves the map and projects the shortcut; 1 keeps both."""
        super().__init__()
        self.mainstream = nn.Sequential(
            OrderedDict(
                [
                    (
                        "conv1",
                        nn.Conv2d(dim_in, dim_out, kernel_size=3, stride=stride, padding=1, bias=False),
                    ),
                    ("norm1", MyLayerNorm(dim_out)),
                    ("act", ActFunc()),
                    ("conv2", nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1, bias=False)),
                    ("norm2", MyLayerNorm(dim_out)),
                ]
            )
        )
        self.downsample = (
            nn.Sequential(
                OrderedDict(
                    [
                        ("conv", nn.Conv2d(dim_in, dim_out, kernel_size=1, stride=stride, bias=False)),
                        ("norm", MyLayerNorm(dim_out)),
                    ]
                )
            )
            if stride == 2
            else nn.Identity()
        )
        self.act = ActFunc()

    def forward(self, x: Tensor) -> Tensor:
        """Residual block on a (N, C, H, W) map."""
        out = self.mainstream(x)
        out += self.downsample(x)
        return self.act(out)


# conv_num -> (blocks per stage, channel ratio per stage)
ARCH_SETTINGS = {
    2: ((1, 1), (1, 1)),
    3: ((1, 1, 1), (1, 1, 1)),
    5: ((1, 1, 1, 1, 1), (2, 4, 4, 8, 8)),
    6: ((1, 1, 1, 1, 1, 1), (2, 2, 4, 4, 8, 8)),
}


class ResNetAdapter(nn.Module):
    """Stride-2 residual stages, then pooling to `shape_out`: (N, H*W, C_in) -> (N, h*w, C_out)."""

    def __init__(self, dim_in: int, dim_out: int, shape_out: tuple[int, int], conv_num: int = 2) -> None:
        """`conv_num` picks the stages from `ARCH_SETTINGS`."""
        super().__init__()
        stage_blocks, dim_ratio = ARCH_SETTINGS[conv_num]
        self.shape_out = tuple(shape_out)
        dims, strides = [dim_in], []
        for ratio, block_num in zip(dim_ratio, stage_blocks, strict=True):
            dims += [int(ratio * dim_in)] * block_num
            strides += [2] + [1] * (block_num - 1)
        stage_idx = [i for i, block_num in enumerate(stage_blocks) for _ in range(block_num)]
        self.downsample_blocks = nn.Sequential(
            OrderedDict(
                (f"{si}_{bi}", ResBlock(di, do, stride=st))
                for bi, (si, di, do, st) in enumerate(
                    zip(stage_idx, dims[:-1], dims[1:], strides, strict=True)
                )
            )
        )
        self.patch_merging = AdaptivePatchMerging(dims[-1], dim_out)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        """Tokens (N, height * width, C_in) of a row-major patch grid to (N, h * w, C_out)."""
        n, _, c = x.shape
        x = x.view(n, height, width, c).permute(0, 3, 1, 2).contiguous()
        x = self.downsample_blocks(x)
        x = self.patch_merging(x, self.shape_out)
        return x.reshape(n, -1, x.shape[-1])


class MultiViewFuser(nn.Module):
    """Alternating attention within each view and across all views, before the adapter."""

    def __init__(
        self,
        dim_in: int,
        depth: int = 1,
        num_heads: int = 8,
        mlp_ratio: float = 1.0,
        drop_p: float = 0.0,
        use_view_embed: bool = True,
        num_views: int = 3,
    ) -> None:
        """`depth` pairs of pre-norm transformer layers; `num_views` sizes the learned view embedding."""
        super().__init__()
        if depth < 1:
            raise ValueError(f"pre-adapter fusion depth must be >= 1, got {depth}")
        if dim_in % num_heads != 0:
            raise ValueError(f"dim ({dim_in}) must be divisible by num_heads ({num_heads})")
        self.dim = dim_in
        self.num_views = num_views
        if use_view_embed:
            self.view_embed: nn.Parameter | None = nn.Parameter(torch.zeros(1, num_views, 1, dim_in))
            nn.init.normal_(self.view_embed, std=0.02)
        else:
            self.view_embed = None

        def make_layer() -> nn.Module:
            return nn.TransformerEncoderLayer(
                d_model=dim_in,
                nhead=num_heads,
                dim_feedforward=int(dim_in * mlp_ratio),
                dropout=drop_p,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )

        self.frame_blocks = nn.ModuleList([make_layer() for _ in range(depth)])
        self.global_blocks = nn.ModuleList([make_layer() for _ in range(depth)])
        self.norm = nn.LayerNorm(dim_in)

    def forward(self, scene_tokens: Tensor) -> Tensor:
        """Fuse (B, V, P, D) tokens across views; one view passes through."""
        batch_size, num_views, num_patches, dim = scene_tokens.shape
        if dim != self.dim:
            raise ValueError(f"Feature dim mismatch: expected {self.dim}, got {dim}")
        if num_views == 1:
            return scene_tokens
        if num_views > self.num_views:
            raise ValueError(f"num_views ({num_views}) exceeds num_views ({self.num_views})")
        x = scene_tokens
        if self.view_embed is not None:
            x = x + self.view_embed[:, :num_views].to(device=x.device, dtype=x.dtype)
        for frame_block, global_block in zip(self.frame_blocks, self.global_blocks, strict=True):
            x = frame_block(x.reshape(batch_size * num_views, num_patches, dim))
            x = global_block(x.reshape(batch_size, num_views * num_patches, dim))
        return self.norm(x.reshape(batch_size, num_views, num_patches, dim))


def resize_shape(height: int, width: int, patch_size: int = PATCH_SIZE) -> tuple[int, int]:
    """RTPolicy's `get_resize_shape`: width to the nearest patch multiple, height scaled to match."""
    target_width = round(width / patch_size) * patch_size
    target_height = round(height * (target_width / width) / patch_size) * patch_size
    return int(target_height), int(target_width)


def preprocess_images(images: Tensor, patch_size: int = PATCH_SIZE) -> Tensor:
    """RTPolicy's image path for frames in [0, 1]: bilinear resize to patch multiples, center crop, ImageNet norm.

    The crop only bites on portrait frames (height is capped at the width).
    """
    height, width = resize_shape(*images.shape[-2:], patch_size=patch_size)
    if (height, width) != tuple(images.shape[-2:]):
        images = TF.resize(images, [height, width], interpolation=InterpolationMode.BILINEAR, antialias=True)
    images = images.clamp(0.0, 1.0)
    crop_width = (width // patch_size) * patch_size
    crop_height = min((height // patch_size) * patch_size, crop_width)
    top, left = (height - crop_height) // 2, (width - crop_width) // 2
    images = images[..., top : top + crop_height, left : left + crop_width]
    mean = images.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (images - mean) / std


class RTPolicyVisionEncoder(nn.Module):
    """Camera frames (B, V, 3, H, W) in [0, 1] -> (B, V * h * w, dim_out) compressed scene tokens."""

    def __init__(
        self,
        backbone: DINOv3ConvNextModel,
        num_views: int,
        freeze_backbone: bool,
        fuser_depth: int,
        fuser_num_heads: int,
        fuser_mlp_ratio: float,
        adapter_dim_out: int,
        adapter_shape_out: tuple[int, int],
        adapter_conv_num: int,
    ) -> None:
        """Wrap `backbone` (frozen when `freeze_backbone`) with the fuser and the adapter."""
        super().__init__()
        dim = backbone.config.hidden_sizes[-1]
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        # One view has nothing to fuse; RTPolicy's fuser returns it unchanged.
        self.mv_fuser = (
            MultiViewFuser(
                dim,
                depth=fuser_depth,
                num_heads=fuser_num_heads,
                mlp_ratio=fuser_mlp_ratio,
                num_views=num_views,
            )
            if num_views > 1
            else None
        )
        self.model_adapter = ResNetAdapter(dim, adapter_dim_out, adapter_shape_out, conv_num=adapter_conv_num)
        self.num_tokens_per_view = adapter_shape_out[0] * adapter_shape_out[1]
        self.dim_out = adapter_dim_out

    def forward(self, images: Tensor, backbone: Callable[[Tensor], Tensor] | None = None) -> Tensor:
        """Encode, fuse and compress the views; `backbone` (pixels -> hidden states) replaces the backbone call."""
        batch_size, num_views = images.shape[:2]
        pixels = preprocess_images(images.flatten(0, 1))
        height, width = pixels.shape[-2] // PATCH_SIZE, pixels.shape[-1] // PATCH_SIZE
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            if backbone is not None:
                hidden = backbone(pixels)
            else:
                hidden = self.backbone(pixel_values=pixels).last_hidden_state
            # The first token is the pooled feature; the rest is the patch grid.
            feats = hidden[:, 1:]
        tokens = feats.reshape(batch_size, num_views, height * width, feats.shape[-1])
        if self.mv_fuser is not None:
            tokens = self.mv_fuser(tokens)
        out = self.model_adapter(tokens.flatten(0, 1), height, width)
        return out.reshape(batch_size, num_views * out.shape[1], out.shape[-1])
