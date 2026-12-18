"""Constants for base trainer configurations in MIST."""

import dataclasses
from collections.abc import Sequence


@dataclasses.dataclass(frozen=True)
class TrainerConstants:
    """Configuration constants for base trainer."""

    # Epsilon value for numerical stability in optimizers.
    OPTIMIZER_EPS: float = 1e-8

    # Gradient clipping value.
    GRAD_CLIP_VALUE: float = 1.0

    # FP16 training leaves FP16 for the rest of the fold, for BF16 if the GPU has
    # it and FP32 otherwise, after this many steps in a row with a NaN or inf loss,
    # or once the gradient scale falls below the minimum. Gradient scaling skips
    # the occasional overflow on its own; these catch training that keeps failing.
    FP16_MAX_NONFINITE_STEPS: int = 20
    FP16_MIN_GRAD_SCALE: float = 1.0

    # Loss names that require sddl_spacing_xyz at construction.
    SPACING_AWARE_LOSSES: frozenset[str] = frozenset({"volumetric_sddl", "vessel_sddl"})

    # Loss names that require precomputed distance transform maps (DTMs).
    DTM_AWARE_LOSSES: frozenset[str] = frozenset({"bl", "hdos", "dwce"})

    # Loss names that blend two terms via a schedulable alpha weight.
    COMPOSITE_LOSSES: frozenset[str] = frozenset(
        {"bl", "hdos", "dwce", "cldice", "volumetric_sddl", "vessel_sddl"}
    )

    # SDDL defaults.
    DEFAULT_SDDL_SPACING: Sequence[float] = (1.0, 1.0, 1.0)
    DEFAULT_SDDL_TAU_MM: str = "auto"
    DEFAULT_SDDL_TAU_MM_SAFETY_FACTOR: float = 1.25

    # Model selection. With a validation split carved from the training data
    # (val_percent > 0), the saved model is the one with the lowest validation
    # loss after exponential smoothing with this decay, which damps
    # epoch-to-epoch noise (nnU-Net smooths its pseudo-Dice the same way).
    VAL_LOSS_EMA_DECAY: float = 0.9

    # Fewer validation cases than this make best-model selection noisy.
    MIN_VAL_CASES_FOR_SELECTION: int = 5
