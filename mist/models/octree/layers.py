"""Transformer and decoder primitives for octree segmentation."""

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def cell_centers(grid: Sequence[int]) -> torch.Tensor:
    """Centers of a regular grid of cells in [0, 1]^3, shape (gx, gy, gz, 3)."""
    axes = [(torch.arange(g, dtype=torch.float32) + 0.5) / g for g in grid]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


class Rotary3D(nn.Module):
    """3D rotary position embedding from continuous token centers in voxels.

    Each head's first 6 * n channels are rotated in pairs: n frequencies per
    axis, with wavelengths spaced geometrically between min_wavelength and
    max_wavelength voxels. The remaining channels are left as they are.
    """

    def __init__(self, head_dim: int, min_wavelength: float = 4.0, max_wavelength: float = 512.0):
        super().__init__()
        per_axis = (head_dim // 3) // 2
        if per_axis < 1:
            raise ValueError(f"head_dim {head_dim} is too small for 3D rotary embeddings.")
        wavelengths = torch.logspace(
            math.log10(min_wavelength), math.log10(max_wavelength), per_axis
        )
        self.register_buffer("freqs", 2 * math.pi / wavelengths, persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, 3) voxel positions -> cos and sin, each (B, 1, T, 3n)."""
        angles = (positions.float()[..., None] * self.freqs).flatten(-2)
        return angles.cos()[:, None], angles.sin()[:, None]


def apply_rotary(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate channel pairs of t (B, H, T, head_dim) by the given angles."""
    r = 2 * cos.shape[-1]
    cos, sin = cos.to(t.dtype), sin.to(t.dtype)
    x1, x2 = t[..., :r:2], t[..., 1:r:2]
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return torch.cat([rotated, t[..., r:]], dim=-1)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with fused scaled dot-product attention."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(
        self,
        x: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        if rope is not None:
            # Q and K share the same positions. Applying the identical element-
            # wise rotation to their existing packed view batches kernel launches
            # without changing arithmetic or allocating an input stack.
            q, k = apply_rotary(qkv[:2], *rope).unbind(0)
        else:
            q, k = qkv[:2].unbind(0)
        v = qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


class Decoder(nn.Module):
    """Fine token grid -> full-resolution logits, Primus-style transposed convs.

    The input image is concatenated before the final convolutions so the
    blocky token output can align to image edges.
    """

    def __init__(self, dim: int, in_channels: int, n_classes: int, stride: int, width: int = 32):
        super().__init__()
        n_up = int(math.log2(stride))
        if 2**n_up != stride:
            raise ValueError(f"Fine token size must be a power of two, got {stride}.")
        chans = [dim] + [max(width, dim // 2 ** (i + 1)) for i in range(n_up)]
        layers: list[nn.Module] = []
        for c_in, c_out in zip(chans[:-1], chans[1:], strict=True):
            layers += [
                nn.ConvTranspose3d(c_in, c_out, 2, 2),
                nn.InstanceNorm3d(c_out, affine=True),
                nn.LeakyReLU(0.01, inplace=True),
            ]
        self.up = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv3d(chans[-1] + in_channels, width, 3, padding=1),
            nn.InstanceNorm3d(width, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(width, n_classes, 1),
        )

    def forward(self, fmap: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.up(fmap), image], dim=1))
