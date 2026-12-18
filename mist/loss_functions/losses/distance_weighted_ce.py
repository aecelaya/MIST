"""Distance-weighted cross-entropy (DWCE) loss for segmentation tasks."""

from typing import Any

import torch
from torch.nn import functional as F

from mist.loss_functions.loss_registry import register_loss
from mist.loss_functions.losses.dice_cross_entropy import DiceCELoss


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(x)) for x <= 0."""
    x = x.clamp(max=-1e-7)
    return torch.where(
        x > -0.6931471805599453,  # -log(2)
        torch.log(-torch.expm1(x)),
        torch.log1p(-torch.exp(x)),
    )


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

    Attributes:
        power: Exponent on |dtm| for the voxel weights.
        exclude_background: Whether to exclude class 0 from the Dice+CE term.
            The distance-weighted term always excludes the background.
    """

    def __init__(
        self,
        exclude_background: bool = False,
        power: float = 1.0,
        **kwargs: Any,
    ):
        """Initialize the DWCE loss.

        Args:
            exclude_background: If True, class 0 is excluded from Dice/CE.
                The distance-weighted term always excludes the background.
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

        # 2. Distance-weighted term on foreground classes only, in float32 so
        # the logs stay stable under mixed precision.
        y_true_onehot, _ = self.preprocess(y_true, y_pred)
        if not self.exclude_background:
            y_true_onehot = y_true_onehot[:, 1:]
        log_p = F.log_softmax(y_pred.float(), dim=1)[:, 1:]
        log_not_p = _log1mexp(log_p)
        weights = dtm[:, 1:].float().abs() ** self.power

        bce = -(y_true_onehot * log_p + (1.0 - y_true_onehot) * log_not_p)
        numerator = torch.sum(weights * bce, dim=self.spatial_dims_3d)
        denominator = torch.sum(weights, dim=self.spatial_dims_3d) + self.avoid_division_by_zero
        distance_loss = torch.mean(numerator / denominator)

        return alpha * region_loss + (1.0 - alpha) * distance_loss
