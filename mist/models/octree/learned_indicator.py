"""Split and sibling-merge policies using the existing CNN feature pyramid."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from mist.models.octree.tokenizer import ChannelNorm3d


class LearnedIndicator(nn.Module):
    """Small heads on shared image features and the current transformer state.

    Merge predictions describe parent groups, using the mean and channel range
    over all eight children. This module never receives segmentation labels.
    """

    def __init__(self, dim: int, levels: int, width: int = 32, detach_features: bool = False):
        super().__init__()
        self.levels = levels
        self.detach_features = detach_features
        self.image = nn.Conv3d(dim, width, 1)
        self.state = nn.Conv3d(dim, width, 1)
        self.level_embed = nn.Embedding(levels, width)
        self.pass_embed = nn.Embedding(levels, width)
        self.fuse = nn.Sequential(nn.Conv3d(2 * width, width, 1), ChannelNorm3d(width), nn.GELU())
        self.split = nn.Conv3d(width, 1, 1)
        self.merge = nn.Sequential(
            nn.Conv3d(2 * width, width, 1), nn.GELU(), nn.Conv3d(width, 1, 1)
        )

    def prepare(self, image_features):
        """Project shared image features once, retaining their training graph."""
        prepared = []
        for level, image in enumerate(image_features):
            assert image is not None
            if self.detach_features:
                image = image.detach()
            bias = self.level_embed.weight[level][None, :, None, None, None]
            prepared.append(self.image(image) + bias)
        return prepared

    def forward(self, prepared_images, current: torch.Tensor, pass_index: int):
        if self.detach_features:
            current = current.detach()
        splits, merges = [], [None]
        for level, image in enumerate(prepared_images):
            factor = 2 ** (self.levels - 1 - level)
            state = current if factor == 1 else F.avg_pool3d(current, factor)
            bias = self.pass_embed.weight[pass_index]
            features = self.fuse(
                torch.cat(
                    [image + bias[None, :, None, None, None], self.state(state)], dim=1
                )
            )
            splits.append(self.split(features)[:, 0])
            if level:
                mean = F.avg_pool3d(features, 2)
                spread = F.max_pool3d(features, 2) + F.max_pool3d(-features, 2)
                merges.append(self.merge(torch.cat([mean, spread], dim=1))[:, 0])
        return splits, merges


def indicator_targets(
    target: torch.Tensor,
    state_logits: torch.Tensor,
    sizes: Sequence[int],
    focus_classes: Sequence[int] | None = None,
):
    """Detached geometry/error targets; tiny focus-class regions survive pooling.

    By default every nonzero class is focused. An explicit empty list uses
    mixed labels and prediction errors. A nonempty focus list targets any
    focus-class presence or error, rather than every background/organ boundary.
    Merge safety still considers all classes and never removes a focus class.
    """
    if focus_classes is None:
        focus_classes = tuple(range(1, state_logits.shape[1]))
    with torch.no_grad():
        labels = target.float()
        prediction = F.interpolate(
            state_logits.detach().float(),
            size=target.shape[2:],
            mode="trilinear",
            align_corners=False,
        ).argmax(1, keepdim=True)
        error = (prediction != target).float()
        focus = torch.zeros_like(labels, dtype=torch.bool)
        predicted_focus = torch.zeros_like(focus)
        for cls in focus_classes:
            focus |= target == cls
            predicted_focus |= prediction == cls
        focus_error = (focus != predicted_focus).float()
        splits, merges = [], []
        for size in sizes:
            high = F.max_pool3d(labels, size)
            low = -F.max_pool3d(-labels, size)
            unsafe = (high != low) | (F.max_pool3d(error, size) > 0)
            if focus_classes:
                presence = F.max_pool3d(focus.float(), size) > 0
                risk = presence | (F.max_pool3d(focus_error, size) > 0)
                unsafe |= presence
            else:
                risk = unsafe
            splits.append(risk[:, 0])
            merges.append(~unsafe[:, 0])
        return splits, merges[:-1]


def balanced_binary_loss(logits, target, mask):
    """Average positive/negative cell losses equally when both are present."""
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    positive, negative = mask & target, mask & ~target
    counts = torch.stack([positive.sum(), negative.sum()])
    means = torch.stack([(loss * positive).sum(), (loss * negative).sum()]) / counts.clamp_min(1)
    present = (counts > 0).to(loss.dtype)
    return (means * present).sum() / present.sum().clamp_min(1), mask.any().to(loss.dtype)


def indicator_losses(records, target, sizes, focus_classes):
    """Balanced BCE on active leaves and eligible eight-child merge groups."""
    split_terms, merge_terms = [], []
    for record in records:
        split_targets, merge_targets = indicator_targets(
            target, record["state_logits"], sizes, focus_classes
        )
        split_terms.extend(
            balanced_binary_loss(logits, truth, mask)
            for logits, truth, mask in zip(
                record["split_logits"], split_targets[:-1], record["split_masks"], strict=True
            )
        )
        merge_terms.extend(
            balanced_binary_loss(logits, truth, mask)
            for logits, truth, mask in zip(
                record["merge_logits"], merge_targets, record["merge_masks"], strict=True
            )
        )

    def average(terms):
        if not terms:
            return target.new_zeros((), dtype=torch.float32)
        losses, present = zip(*terms, strict=True)
        return torch.stack(losses).sum() / torch.stack(present).sum().clamp_min(1)

    return average(split_terms), average(merge_terms)
