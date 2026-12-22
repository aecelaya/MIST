"""Shared convolutional features for adaptive and uniform octree tokens."""

from collections.abc import Sequence

import torch
from torch import nn


class ChannelNorm3d(nn.Module):
    """LayerNorm over channels, including when a coarse grid is only 1³."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


class ResidualStage(nn.Module):
    """Two local convolutions with a normalized residual projection."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, stride, 1, bias=False),
            ChannelNorm3d(out_channels),
            nn.GELU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            ChannelNorm3d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride, bias=False),
                ChannelNorm3d(out_channels),
            )
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.body(x) + self.skip(x))


class TokenProjection(nn.Module):
    """A scale-specific projection with controlled token feature magnitudes."""

    def __init__(self, channels: int, dim: int):
        super().__init__()
        self.projection = nn.Conv3d(channels, dim, 1)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)
        return self.norm(x.movedim(1, -1)).movedim(-1, 1)


class CNNTokenizer(nn.Module):
    """PrimusV2-style residual pyramid with a projection for each cell size.

    Early convolutional stages are shared across scales. Adaptive passes reuse
    the returned feature maps; mesh refinement never reruns the CNN. Uniform
    inference requests only its chosen scale and skips deeper, unused stages.
    All projections normalize over channels without a learned scale factor.
    """

    def __init__(self, in_channels: int, dim: int, sizes: Sequence[int], width: int = 16):
        super().__init__()
        if not isinstance(width, int) or width < 2:
            raise ValueError("tokenizer_width must be an integer >= 2.")
        if not sizes or len(set(sizes)) != len(sizes) or any(s < 2 or s & (s - 1) for s in sizes):
            raise ValueError("CNN token cell sizes must be distinct powers of two >= 2.")
        self.sizes = tuple(sizes)
        self.stem = ResidualStage(in_channels, width)
        self.strides = tuple(2**i for i in range(1, max(sizes).bit_length()))
        channels, stages = {}, []
        current = width
        for i, stride in enumerate(self.strides):
            out_channels = width * 2 ** min(i, 3)
            stages.append(ResidualStage(current, out_channels, stride=2))
            channels[stride] = out_channels
            current = out_channels
        self.stages = nn.ModuleList(stages)
        self.projections = nn.ModuleList([TokenProjection(channels[s], dim) for s in sizes])

    def forward(
        self, x: torch.Tensor, levels: Sequence[int] | None = None
    ) -> list[torch.Tensor | None]:
        levels = tuple(range(len(self.sizes))) if levels is None else tuple(levels)
        if not levels or any(level < 0 or level >= len(self.sizes) for level in levels):
            raise ValueError("levels must select at least one valid tokenizer scale.")
        requested = {self.sizes[level]: level for level in levels}
        output: list[torch.Tensor | None] = [None] * len(self.sizes)
        x = self.stem(x)
        for stride, stage in zip(self.strides, self.stages, strict=True):
            if stride > max(requested):
                break
            x = stage(x)
            if stride in requested:
                level = requested[stride]
                output[level] = self.projections[level](x)
        return output

    def freeze_except(self, level: int) -> None:
        """Exclude unused uniform branches from optimization and DDP reduction."""
        for stride, stage in zip(self.strides, self.stages, strict=True):
            if stride > self.sizes[level]:
                stage.requires_grad_(False)
        for index, projection in enumerate(self.projections):
            if index != level:
                projection.requires_grad_(False)
