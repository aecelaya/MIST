"""Memory-bounded CPU validation Dice, using the existing MIST loss formula."""

import itertools

import torch

from mist.loss_functions import loss_utils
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
