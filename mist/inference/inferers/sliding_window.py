"""Sliding window inferer implementation using MONAI."""

from collections.abc import Callable
from typing import Any

import monai
import torch

# MIST imports.
from mist.inference.inference_constants import InferenceConstants as ic
from mist.inference.inference_utils import get_default_device
from mist.inference.inferers.base import AbstractInferer
from mist.inference.inferers.inferer_registry import register_inferer
from mist.utils.console import print_warning


def predict_with_fallback(
    inputs: torch.Tensor,
    sw_batch_size: int,
    device: torch.device | str,
    **kwargs: Any,
) -> torch.Tensor:
    """Run sliding window inference, recovering from running out of memory.

    Memory depends on the image as well as the batch, so no plan can guarantee a
    fit. On running out of memory this halves the batch and tries again, which
    changes the predictions only by floating-point rounding. At a batch of 1 it
    stitches the result on the CPU, as nnU-Net does for large images, which is
    slower but takes far less GPU memory.

    Args:
        inputs: Image tensor of shape (1, C, D, H, W).
        sw_batch_size: How many patches to predict at once.
        device: Where to stitch the output.
        **kwargs: Other arguments for MONAI's sliding_window_inference.

    Returns:
        The prediction, on `device` or, after falling back, on the CPU.
    """
    batch, stitch_device = sw_batch_size, torch.device(device)
    while True:
        try:
            return monai.inferers.sliding_window_inference(  # type: ignore[attr-defined]
                inputs=inputs, sw_batch_size=batch, device=stitch_device, **kwargs
            )
        except torch.cuda.OutOfMemoryError:
            if batch == 1 and stitch_device.type == "cpu":
                raise
        if batch > 1:
            batch //= 2
            print_warning(f"Ran out of GPU memory; retrying with {batch} patches at once.")
        else:
            stitch_device = torch.device("cpu")
            print_warning("Ran out of GPU memory; stitching this image on the CPU instead.")
        torch.cuda.empty_cache()


@register_inferer("sliding_window")
class SlidingWindowInferer(AbstractInferer):
    """Sliding window inference using MONAI's built-in API."""

    def __init__(
        self,
        patch_size: tuple[int, int, int],
        sw_batch_size: int = 1,
        patch_overlap: float = 0.5,
        patch_blend_mode: str = "gaussian",
        device: str | torch.device | None = None,
    ):
        """Initialize the sliding window inferer.

        This is a 3D sliding window inferer that uses MONAI's built-in API for
        sliding window inference. It allows for flexible patch sizes, overlap,
        and blending modes. The inferer is designed to work with 3D images and
        models.

        Args:
            patch_size: Tuple representing the size of each patch (D, H, W).
            sw_batch_size: Number of patches to process per forward pass.
                Higher values improve GPU utilization at the cost of memory.
                Default is 1.
            patch_overlap: Fractional overlap between patches must be in the
                range [0, 1). Default is 0.5.
            patch_blend_mode: Blending mode to use (i.e., "gaussian" or
                "constant"). Default is "gaussian".
            device: Device to run inference on. If None, defaults to "cuda" if
                available or "cpu" otherwise.
        """
        # Initialize the base class.
        super().__init__()

        # Validate input parameters.
        if len(patch_size) != 3:
            raise ValueError(f"patch_size must be a tuple of length 3, got: {patch_size}")
        if not all(isinstance(dim, int) and dim > 0 for dim in patch_size):
            raise ValueError(f"All patch dimensions must be positive integers, got: {patch_size}")
        if not isinstance(sw_batch_size, int) or sw_batch_size < 1:
            raise ValueError(f"sw_batch_size must be a positive integer, got: {sw_batch_size}")
        if not 0 <= patch_overlap < 1:
            raise ValueError(f"patch_overlap must be in the range [0, 1), got: {patch_overlap}")
        if patch_blend_mode not in ic.SLIDING_WINDOW_PATCH_BLEND_MODES:
            raise ValueError(
                f"Unsupported blend mode: '{patch_blend_mode}'. Supported "
                f"modes: {sorted(ic.SLIDING_WINDOW_PATCH_BLEND_MODES)}"
            )

        # Set the patch size, sw_batch_size, overlap, and blend mode.
        self.patch_size = patch_size
        self.sw_batch_size = sw_batch_size
        self.patch_overlap = patch_overlap
        self.patch_blend_mode = patch_blend_mode

        # Set the device for inference.
        self.device = device or get_default_device()

    def __eq__(self, other: object) -> bool:
        """Compare inferers including their sliding window configuration.

        The base class compares by registry name only, which would make two
        sliding window inferers with different patch sizes or overlap equal.
        """
        return (
            super().__eq__(other)
            and isinstance(other, SlidingWindowInferer)
            and self.patch_size == other.patch_size
            and self.sw_batch_size == other.sw_batch_size
            and self.patch_overlap == other.patch_overlap
            and self.patch_blend_mode == other.patch_blend_mode
            and self.device == other.device
        )

    # Defining __eq__ would otherwise set __hash__ to None; keep the base
    # class's name-based hash (equal objects still hash equal).
    __hash__ = AbstractInferer.__hash__

    def infer(
        self,
        image: torch.Tensor,
        model: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Apply sliding window inference on an input image.

        Args:
            image: Input image tensor of shape (1, C, D, H, W).
            model: PyTorch model used for prediction.

        Returns:
            prediction: Softmax prediction tensor of shape (1, C, D, H, W).
        """
        # Run MONAI's sliding window inference.
        # MONAI stubs don't fully annotate sliding_window_inference.
        prediction = predict_with_fallback(
            inputs=image,
            roi_size=self.patch_size,
            sw_batch_size=self.sw_batch_size,
            predictor=model,
            overlap=self.patch_overlap,
            mode=self.patch_blend_mode,
            device=self.device,
        )

        # Apply softmax to the prediction tensor.
        return _softmax_with_fallback(prediction)


def _softmax_with_fallback(prediction: torch.Tensor) -> torch.Tensor:
    """Reuse stitched logits on CPU if the full-volume GPU softmax cannot fit.

    The sliding-window fallback only covers stitching. Its result can fit on
    GPU even when an additional same-sized probability tensor cannot. Keep the
    completed logits and avoid repeating network inference in that case.
    """
    try:
        return torch.nn.functional.softmax(prediction, dim=ic.SOFTMAX_AXIS)
    except torch.cuda.OutOfMemoryError:
        if prediction.device.type != "cuda":
            raise
        print_warning("Ran out of GPU memory; computing this image's softmax on the CPU instead.")
        cpu_prediction = prediction.cpu()
    # Leave the exception handler first so its traceback releases GPU tensors.
    del prediction
    torch.cuda.empty_cache()
    return torch.nn.functional.softmax(cpu_prediction, dim=ic.SOFTMAX_AXIS)
