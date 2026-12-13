"""Predictor class to chain together inference, TTA, and ensembling."""

from collections.abc import Callable, Iterable, Iterator

import torch

from mist.inference.ensemblers.base import AbstractEnsembler
from mist.inference.ensemblers.mean import MeanEnsembler
from mist.inference.inference_utils import get_default_device
from mist.inference.inferers.base import AbstractInferer
from mist.inference.tta.transforms import AbstractTransform
from mist.utils import hardware


class Predictor:
    """Performs inference with test time augmentation and ensembling.

    This class orchestrates the entire inference pipeline, including applying
    TTA transforms, running inference with multiple models, and ensembling the
    predictions.

    Attributes:
        models: List of PyTorch models to use for inference.
        inferer: An instance of a subclass of AbstractInferer to run inference.
        ensembler: An instance of a subclass of AbstractEnsembler to aggregate
            outputs.
        tta_transforms: List of TTA transforms to apply. Predefined lists of
            transforms are available as TTA strategies in the
            mist.inference.tta.strategies module.
        device: Torch device to use for inference. If None, defaults to CUDA if
            available, otherwise CPU.
        use_amp: Whether to use automatic mixed precision (AMP) during
            inference. Only applied when CUDA is available. Default is False.
    """

    def __init__(
        self,
        models: list[Callable[[torch.Tensor], torch.Tensor]],
        inferer: AbstractInferer,
        ensembler: AbstractEnsembler,
        tta_transforms: list[AbstractTransform],
        device: str | torch.device | None = None,
        use_amp: bool = False,
    ):
        """Initialize the predictor.

        Args:
            models: List of PyTorch models.
            inferer: A subclass of AbstractInferer.
            ensembler: A subclass of AbstractEnsembler to aggregate outputs.
            tta_transforms: List of TTA transforms. Predefined lists of
                transforms are available as tta strategies in the
                mist.inference.tta.strategies module.
            device: Torch device to use for inference.
            use_amp: Whether to use automatic mixed precision during inference.
                Only takes effect when CUDA is available.
        """
        self.models = models
        self.inferer = inferer
        self.ensembler = ensembler
        self.tta_transforms = tta_transforms
        self.device = device or get_default_device()
        # Resolve AMP against the current hardware so a config trained on an
        # Ampere GPU (amp=True) still falls back to FP32 when inference runs on
        # a pre-Ampere card or CPU.
        self.use_amp = hardware.resolve_amp(use_amp)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Call the predictor like a function."""
        return self.predict(image)

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        """Run prediction with TTA and ensembling.

        Args:
            image: Input tensor of shape (1, C, D, H, W).

        Returns:
            Combined prediction tensor of shape (1, C, D, H, W).
        """
        image = image.to(self.device)
        amp_context = hardware.autocast_context(self.use_amp)
        with amp_context:
            return self._ensemble(self._predict_models(image))

    def _ensemble(self, predictions: Iterable[torch.Tensor]) -> torch.Tensor:
        """Stream the standard mean; preserve custom ensemblers' list contract."""
        if type(self.ensembler) is MeanEnsembler:
            return self.ensembler.combine_iter(predictions)
        return self.ensembler(list(predictions))

    def _predict_models(self, image: torch.Tensor) -> Iterator[torch.Tensor]:
        for model in self.models:
            yield self._ensemble(self._predict_tta(image, model))

    def _predict_tta(
        self, image: torch.Tensor, model: Callable[[torch.Tensor], torch.Tensor]
    ) -> Iterator[torch.Tensor]:
        for transform in self.tta_transforms:
            augmented_image = transform(image)
            prediction = self.inferer(augmented_image, model)
            cpu_prediction = prediction.cpu()
            # Merely appending a CPU copy leaves these GPU locals alive during
            # the next inference call. Drop them before yielding any result.
            del prediction, augmented_image
            # Inverse flips can also allocate a full-volume tensor: run on CPU.
            restored = transform.inverse(cpu_prediction)
            del cpu_prediction
            yield restored
            del restored
