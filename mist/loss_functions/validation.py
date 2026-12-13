"""Memory-bounded CPU validation Dice, using the existing MIST loss formula."""

import itertools

import torch

from mist.loss_functions import loss_utils
from mist.loss_functions.base import SegmentationLoss
from mist.loss_functions.losses.dice import DiceLoss


@torch.no_grad()
def cpu_validation_dice(
    criterion: DiceLoss,
    label: torch.Tensor,
    prediction: torch.Tensor,
    max_elements: int = 4 * 1024 * 1024,
) -> torch.Tensor:
    """Accumulate class sums on CPU without moving/one-hot encoding a full volume.

    Inference and input tensors retain their original devices. Only bounded
    spatial tiles are copied to CPU and converted to FP32. Epsilon is applied
    once per full-volume class sum, rather than averaging per-tile Dice scores.
    """
    loss_utils.check_loss_inputs(label, prediction)
    if max_elements < 1 or prediction.shape[0] < 1 or any(n < 1 for n in prediction.shape[2:]):
        raise ValueError("Validation tensors and the tile budget must be nonempty.")
    budget = max(1, max_elements // (prediction.shape[0] * prediction.shape[1]))
    spatial = prediction.shape[2:]
    width = min(spatial[2], budget)
    height = min(spatial[1], max(1, budget // width))
    depth = min(spatial[0], max(1, budget // (width * height)))
    tile = (depth, height, width)
    numerator = denominator = None
    standard_preprocessing = (
        getattr(criterion.preprocess, "__func__", None) is SegmentationLoss.preprocess
    )
    previous_threads = torch.get_num_threads()
    # Large thread pools spend more time coordinating these bounded tiles.
    if previous_threads > 4:
        torch.set_num_threads(4)
    try:
        for start in itertools.product(
            *(range(0, n, step) for n, step in zip(spatial, tile, strict=True))
        ):
            slices = (slice(None), slice(None)) + tuple(
                slice(a, min(n, a + step)) for a, n, step in zip(start, spatial, tile, strict=True)
            )
            target = label[slices].detach().to(device="cpu")
            logits = prediction[slices].detach().to(device="cpu").float()
            if standard_preprocessing:
                num, den = _default_dice_sums(target, logits, criterion.exclude_background)
            else:
                target, probs = criterion.preprocess(target, logits)
                num = torch.square(target - probs).sum(
                    dim=criterion.spatial_dims_3d, dtype=torch.float64
                )
                den = target.square().sum(
                    dim=criterion.spatial_dims_3d, dtype=torch.float64
                ) + probs.square().sum(dim=criterion.spatial_dims_3d, dtype=torch.float64)
            if numerator is None:
                numerator, denominator = num, den
            else:
                numerator += num
                denominator += den
        return (numerator / (denominator + criterion.avoid_division_by_zero)).mean().float()
    finally:
        if previous_threads > 4:
            torch.set_num_threads(previous_threads)


def _default_dice_sums(
    target: torch.Tensor, logits: torch.Tensor, exclude_background: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve FP32 squared-Dice terms without allocating one-hot labels.

    For each voxel, non-target classes contribute p**2 to the numerator,
    while its target class contributes (1-p)**2. Overwrite that one entry
    in the squared-probability buffer after computing denominator sums.
    This avoids subtracting nearly equal global sums for accurate predictions.
    """
    labels = target.long()
    probs = torch.softmax(logits, dim=1)
    squared = probs.square()
    probability_sums = squared.sum(dim=(2, 3, 4), dtype=torch.float64)
    target_probs = probs.gather(1, labels)
    squared.scatter_(1, labels, (1 - target_probs).square())
    numerator = squared.sum(dim=(2, 3, 4), dtype=torch.float64)
    counts = torch.stack([
        torch.bincount(batch.reshape(-1), minlength=probs.shape[1])
        for batch in labels[:, 0]
    ])
    denominator = probability_sums + counts
    if exclude_background:
        numerator = numerator[:, 1:]
        denominator = denominator[:, 1:]
    return numerator, denominator
