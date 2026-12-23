"""Distance-weighted cross-entropy (DWCE) loss for segmentation tasks."""

from typing import Any

import torch
from torch.nn import functional as F

from mist.loss_functions.loss_registry import register_loss
from mist.loss_functions.losses.dice_cross_entropy import DiceCELoss


@register_loss(name="dwce")
class DistanceWeightedCELoss(DiceCELoss):
    """Dice+CE region term plus a distance-weighted cross-entropy term.

    Each foreground voxel's per-class binary cross-entropy is weighted by its
    distance to the ground-truth boundary, taken from the precomputed distance
    transform map (DTM), and normalized per sample and class by the sum of
    the weights:

        w_c(x) = |dtm_c(x)| ** power
        L_dist = mean over (b, c) of sum_x w_c(x) * BCE(p_c(x), y_c(x))
                                     / sum_x w_c(x)
        Loss = alpha * DiceCE + (1 - alpha) * L_dist

    The gradient with respect to a logit is about w_c(x) * (p_c(x) - y_c(x)),
    so voxels that are confidently wrong far from the boundary, such as
    distant false positives, keep a strong gradient. Distance-weighted terms
    with a linear or polynomial error, such as the earlier generalized
    surface loss, lose that gradient as such voxels become confidently wrong.

    For a class absent from the case the normalized DTM is all ones, so the
    term reduces to the mean binary cross-entropy and still penalizes false
    positives.

    Binary cross entropy is evaluated in float32 from each foreground class's
    logit minus logsumexp of the other logits. This avoids clamping log(1 - p)
    and preserves corrective gradients for saturated predictions.

    Attributes:
        power: Exponent on |dtm| for the voxel weights.
        exclude_background: Whether to exclude class 0 from the Dice part of
            the Dice+CE term. CE always includes it, and the
            distance-weighted term always excludes it.
    """

    def __init__(
        self,
        exclude_background: bool = False,
        power: float = 1.0,
        **kwargs: Any,
    ):
        """Initialize the DWCE loss.

        Args:
            exclude_background: If True, class 0 is excluded from the Dice
                part of the Dice+CE term. CE always includes it, and the
                distance-weighted term always excludes it.
            power: Exponent applied to |dtm| for the voxel weights. Must be
                positive. 1.0 (default) did better than 2.0 in our tests.
            kwargs: Additional keyword arguments for future extensions.

        Raises:
            ValueError: If power is not positive.
        """
        super().__init__(exclude_background=exclude_background, **kwargs)
        if power <= 0:
            raise ValueError(f"power must be positive, got {power}.")
        self.power = float(power)

    def forward(
        self,
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Compute the DWCE loss.

        Args:
            y_true: Ground truth labels of shape (B, 1, H, W, D).
            y_pred: Logits of shape (B, C, H, W, D).
            **kwargs: Extra arguments.
                - 'dtm' (torch.Tensor): Precomputed distance transform maps
                  with all C channels, shape (B, C, H, W, D). Required.
                - 'alpha' (float): Weight of the region term. Defaults to 0.5.

        Returns:
            Scalar loss.

        Raises:
            ValueError: If 'dtm' is not provided.
        """
        dtm = kwargs.get("dtm")
        if dtm is None:
            raise ValueError(
                "DistanceWeightedCELoss requires 'dtm' (distance transform map) "
                "to be provided in the arguments."
            )
        alpha = kwargs.get("alpha", 0.5)

        # 1. Region term (respects self.exclude_background).
        region_loss = super().forward(y_true, y_pred, **kwargs)
        if alpha >= 1.0:
            return region_loss

        # 2. Each class-vs-rest margin has sigmoid equal to that class's
        # softmax probability. BCEWithLogits evaluates the same binary CE
        # without rounding or clamping log(1 - p), preserving corrective
        # gradients even when a false positive saturates the softmax.
        logits = y_pred.float()
        terms = []
        for c in range(1, logits.shape[1]):
            rest = torch.cat((logits[:, :c], logits[:, c + 1 :]), dim=1)
            margin = logits[:, c] - torch.logsumexp(rest, dim=1)
            target = (y_true[:, 0] == c).float()
            bce = F.binary_cross_entropy_with_logits(margin, target, reduction="none")
            weights = dtm[:, c].float().abs().pow(self.power)
            numerator = (weights * bce).sum(dim=(1, 2, 3))
            denominator = weights.sum(dim=(1, 2, 3)) + self.avoid_division_by_zero
            terms.append(numerator / denominator)
        distance_loss = torch.stack(terms, dim=1).mean()

        return alpha * region_loss + (1.0 - alpha) * distance_loss
