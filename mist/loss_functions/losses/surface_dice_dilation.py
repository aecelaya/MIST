"""Surface Dice Dilation Losses (Volumetric & Vessel variants).

The surface term is a target-band surrogate inspired by Normalized Surface
Dice (NSD). It dilates the *target* surface into a physical tolerance band
and splits the volume in two:

    B = dilate_tau(boundary(T))       (band: within tau of the target surface)
    F = everything else               (far: more than tau from it)

    L_surf = BandDice + far_weight * FarBCE

    BandDice = 1 - 2 * sum_B(p * t) / (sum_B(p) + sum_B(t))
    FarBCE   = mean over F of BCE(p, t)

per foreground class and sample. BandDice encourages agreement inside the
band; FarBCE penalizes stray false positives and missed regions beyond it,
including false positives in a class absent from the patch. This does not
directly compare the predicted and target surface sets as NSD does.

The band is computed from the target only, with no gradient through it, and
the dilation uses an ellipsoid of radius ``tau_mm`` in millimetres, so the
tolerance is the same physical distance along every axis. FarBCE is evaluated
in float32 from class-vs-rest logits with BCEWithLogits, preserving its
corrective gradient on saturated false positives. BandDice can still saturate
on confident errors inside the band. The composites retain a Dice+CE region
term, whose uniform CE supplies correction there. In multiclass problems,
softmax coupling prevents a per-voxel corrective-gradient guarantee for the
surface term alone.

The module provides two variants:
1. VolumetricSDDL: For blob-like structures (tumors, organs).
   Combines Dice+CE with the surface term.
2. VesselSDDL: For tubular structures (vessels, ducts).
   Combines clDice (topology) with the surface term.

Implementation Note:
    We use the "Composition over Inheritance" pattern for the surface logic
    to avoid Method Resolution Order (MRO) conflicts common when mixing
    complex loss hierarchies (like SegmentationLoss -> Dice -> DiceCELoss).
"""

import math
import warnings
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from mist.loss_functions.loss_registry import register_loss
from mist.loss_functions.loss_utils import get_one_hot
from mist.loss_functions.losses.cl_dice import CLDice
from mist.loss_functions.losses.dice_cross_entropy import DiceCELoss


class SurfaceBandLogic(nn.Module):
    """Surface term: Dice in a tolerance band around the target surface plus
    cross-entropy beyond it.

    Attributes:
        spacing_xyz: The physical voxel spacing in millimeters, stored as
            (sx, sy, sz), matching tensor dims (2, 3, 4) in MIST's
            (B, C, X, Y, Z) layout.
        tau_mm: The resolved surface tolerance in mm. If initialized with
            "auto", this holds the calculated value.
        far_weight: Weight of the cross-entropy term beyond the band.
        eps: Small constant for numerical stability.
        band_kernel: Binary ellipsoid of radius ``tau_mm`` (in voxels per
            axis), shape (1, 1, kx, ky, kz), used to dilate the target surface.
    """

    def __init__(
        self,
        spacing_xyz: Sequence[float],
        tau_mm: float | str,
        tau_safety_factor: float,
        far_weight: float,
        eps: float,
    ):
        """Initialize the surface band logic.

        Args:
            spacing_xyz: Tuple of (sx, sy, sz) voxel spacing in mm.
            tau_mm: Physical surface tolerance in mm.
                - If float: Uses that specific tolerance.
                - If "auto": max(spacing) * tau_safety_factor.
            tau_safety_factor: Multiplier for the auto tolerance.
            far_weight: Weight of the cross-entropy term beyond the band.
                Must be non-negative.
            eps: Numerical stability constant.

        Raises:
            ValueError: If spacing_xyz is not three positive numbers, or
                far_weight is negative, or tau_mm is not positive.
        """
        super().__init__()
        if len(spacing_xyz) != 3:
            raise ValueError(f"sddl_spacing_xyz must be a 3-tuple (sx, sy, sz), got {spacing_xyz}")
        self.spacing_xyz = tuple(float(s) for s in spacing_xyz)
        if min(self.spacing_xyz) <= 0:
            raise ValueError(f"sddl_spacing_xyz must be positive, got {spacing_xyz}")
        if far_weight < 0:
            raise ValueError(f"far_weight must be non-negative, got {far_weight}.")
        self.far_weight = float(far_weight)
        self.eps = float(eps)

        max_spacing = max(self.spacing_xyz)
        if isinstance(tau_mm, str) and tau_mm.lower() == "auto":
            self.tau_mm = max_spacing * float(tau_safety_factor)
        else:
            self.tau_mm = float(tau_mm)
            if self.tau_mm < max_spacing:
                warnings.warn(
                    f"[SDDL] tau_mm ({self.tau_mm:.2f}) < max spacing "
                    f"({max_spacing:.2f}). The tolerance band has no extent "
                    "along the coarse axis.",
                    UserWarning,
                    stacklevel=2,
                )
        if self.tau_mm <= 0:
            raise ValueError(f"tau_mm must be positive, got {self.tau_mm}.")

        self.register_buffer(
            "band_kernel", self._ellipsoid_kernel(self.tau_mm, self.spacing_xyz), persistent=False
        )

    @staticmethod
    def _ellipsoid_kernel(tau: float, spacing: tuple[float, float, float]) -> torch.Tensor:
        """Binary kernel of the voxel offsets whose physical length is <= tau."""
        axes = []
        for s in spacing:
            r = math.floor(tau / s + 1e-6)
            axes.append(torch.arange(-r, r + 1, dtype=torch.float32) * s)
        gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
        ball = (gx**2 + gy**2 + gz**2) <= tau**2 * (1 + 1e-6)
        return ball.float()[None, None]

    def tolerance_band(self, y_onehot: torch.Tensor) -> torch.Tensor:
        """Voxels within tau_mm of the target surface, per class.

        The surface uses a 3x3x3 (26-neighbour) morphological neighbourhood,
        including both sides of the interface. Patch edges are not surfaces.

        Args:
            y_onehot: One-hot target (B, C, X, Y, Z).

        Returns:
            Binary band of the same shape, float32.
        """
        with torch.no_grad(), torch.autocast(device_type=y_onehot.device.type, enabled=False):
            y = y_onehot.float()
            dilated = F.max_pool3d(y, kernel_size=3, stride=1, padding=1)
            eroded = -F.max_pool3d(-y, kernel_size=3, stride=1, padding=1)
            surface = dilated - eroded
            b, c = y.shape[:2]
            kernel = self.band_kernel.to(device=y.device, dtype=y.dtype)
            pad = tuple(k // 2 for k in kernel.shape[2:])
            hits = F.conv3d(surface.reshape(b * c, 1, *y.shape[2:]), kernel, padding=pad)
            return (hits > 0.5).float().reshape(y.shape)

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        """Compute the surface term over the foreground classes.

        Args:
            y_true: Ground-truth labels (B, 1, X, Y, Z).
            y_pred: Logits (B, C, X, Y, Z).

        Returns:
            Scalar loss. The band Dice averages over the (sample, class)
            pairs whose target has a surface in the patch; the far term
            averages over all pairs.
        """
        n_classes = y_pred.shape[1]
        y = get_one_hot(y_true, n_classes)[:, 1:]
        logits = y_pred.float()
        p = F.softmax(logits, dim=1)[:, 1:]

        band = self.tolerance_band(y)
        far = 1.0 - band
        dims = (2, 3, 4)

        # Band Dice, skipping pairs with no target surface (empty band).
        inter = torch.sum(band * p * y, dim=dims)
        denom = torch.sum(band * p, dim=dims) + torch.sum(band * y, dim=dims)
        valid = (band.sum(dim=dims) > 0).to(p.dtype)
        band_dice = 1.0 - 2.0 * inter / (denom + self.eps)
        band_loss = (band_dice * valid).sum() / valid.sum().clamp_min(1.0)

        # sigmoid(z_c - logsumexp(z_rest)) equals the class softmax probability.
        # BCEWithLogits avoids rounding/clamping log(1 - p) on saturated errors.
        terms = []
        for c in range(1, n_classes):
            rest = torch.cat((logits[:, :c], logits[:, c + 1 :]), dim=1)
            margin = logits[:, c] - torch.logsumexp(rest, dim=1)
            terms.append(F.binary_cross_entropy_with_logits(margin, y[:, c - 1], reduction="none"))
        bce = torch.stack(terms, dim=1)
        far_loss = torch.sum(far * bce, dim=dims) / far.sum(dim=dims).clamp_min(1.0)

        return band_loss + self.far_weight * far_loss.mean()


@register_loss(name="volumetric_sddl")
class VolumetricSDDL(DiceCELoss):
    """Combined Volumetric (Dice+CE) + surface tolerance loss.

    Designed for solid organs and tumors (Liver, Kidney, HCC).

    Formula:
        Loss = alpha * 0.5 * (Dice + CE) + (1 - alpha) * L_surf

    Attributes:
        surface_logic (SurfaceBandLogic): Computes the surface term.
    """

    def __init__(
        self,
        sddl_spacing_xyz: Sequence[float],
        tau_mm: float | str = "auto",
        tau_safety_factor: float = 1.25,
        far_weight: float = 1.0,
        eps: float = 1e-6,
        **kwargs,
    ):
        """Initialize Volumetric SDDL.

        Args:
            sddl_spacing_xyz: (sx, sy, sz) voxel spacing in mm. MIST sets it
                from spatial_config.target_spacing.
            tau_mm: Tolerance in mm, or "auto" (default).
            tau_safety_factor: Multiplier if tau_mm="auto".
            far_weight: Weight of the cross-entropy term beyond the band.
            eps: Numerical stability constant.
            **kwargs: Arguments passed to DiceCELoss (e.g., exclude_background).
        """
        super().__init__(**kwargs)
        self.surface_logic = SurfaceBandLogic(
            spacing_xyz=sddl_spacing_xyz,
            tau_mm=tau_mm,
            tau_safety_factor=tau_safety_factor,
            far_weight=far_weight,
            eps=eps,
        )

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor, **kwargs) -> torch.Tensor:
        """Compute the combined loss.

        Args:
            y_true: Ground Truth (B, 1, X, Y, Z).
            y_pred: Logits (B, C, X, Y, Z).
            **kwargs: May contain 'alpha' (float), the Dice+CE weight.
                Defaults to 0.5.

        Returns:
            Weighted loss scalar.
        """
        alpha = kwargs.get("alpha", 0.5)
        loss_vol = super().forward(y_true, y_pred, **kwargs)
        if alpha >= 1.0:
            return loss_vol
        loss_surf = self.surface_logic(y_true, y_pred)
        return alpha * loss_vol + (1.0 - alpha) * loss_surf


@register_loss(name="vessel_sddl")
class VesselSDDL(CLDice):
    """Combined Vessel Topology (CLDice) + surface tolerance loss.

    Designed for thin, tubular structures (Vessels, Ducts, Nerves).

    Formula:
        Loss = alpha * CLDice_Composite + (1 - alpha) * L_surf

    Where CLDice_Composite is:
        cldice_alpha * (Dice+CE) + (1 - cldice_alpha) * clDice (Topology)

    The scheduled ``alpha`` only moves weight between the CLDice composite and
    the surface term; the inner Dice+CE / clDice mix stays at ``cldice_alpha``.

    Attributes:
        cldice_alpha: Fixed Dice+CE weight inside the CLDice composite.
        surface_logic (SurfaceBandLogic): Computes the surface term.
    """

    def __init__(
        self,
        sddl_spacing_xyz: Sequence[float],
        tau_mm: float | str = "auto",
        tau_safety_factor: float = 1.25,
        far_weight: float = 1.0,
        eps: float = 1e-6,
        cldice_alpha: float = 0.5,
        **kwargs,
    ):
        """Initialize Vessel SDDL.

        Args:
            sddl_spacing_xyz: (sx, sy, sz) voxel spacing in mm.
            tau_mm: Tolerance in mm, or "auto".
            tau_safety_factor: Multiplier if tau_mm="auto".
            far_weight: Weight of the cross-entropy term beyond the band.
            eps: Numerical stability constant.
            cldice_alpha: Dice+CE weight inside the CLDice composite. The
                scheduled alpha is not passed through to CLDice, so it is not
                applied twice.
            **kwargs: Arguments passed to CLDice (e.g., iterations, smooth).
        """
        super().__init__(**kwargs)
        self.cldice_alpha = float(cldice_alpha)
        self.surface_logic = SurfaceBandLogic(
            spacing_xyz=sddl_spacing_xyz,
            tau_mm=tau_mm,
            tau_safety_factor=tau_safety_factor,
            far_weight=far_weight,
            eps=eps,
        )

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor, **kwargs) -> torch.Tensor:
        """Compute the combined loss.

        Args:
            y_true: Ground Truth (B, 1, X, Y, Z).
            y_pred: Logits (B, C, X, Y, Z).
            **kwargs: May contain 'alpha' (float), the CLDice composite
                weight. Defaults to 0.5.

        Returns:
            Weighted loss scalar.
        """
        alpha = kwargs.get("alpha", 0.5)
        cl_kwargs = {**kwargs, "alpha": self.cldice_alpha}
        loss_cl = super().forward(y_true, y_pred, **cl_kwargs)
        if alpha >= 1.0:
            return loss_cl
        loss_surf = self.surface_logic(y_true, y_pred)
        return alpha * loss_cl + (1.0 - alpha) * loss_surf
