"""Mean-based softmax ensembler for MIST inference."""

from collections.abc import Iterable

import torch

from mist.inference.ensemblers.base import AbstractEnsembler
from mist.inference.ensemblers.ensembler_registry import register_ensembler


@register_ensembler("mean")
class MeanEnsembler(AbstractEnsembler):
    """Simple averaging ensembler over softmax outputs."""

    def combine(self, predictions: list[torch.Tensor]) -> torch.Tensor:
        """Average a list of predictions element-wise.

        Args:
            predictions: List of soft prediction tensors, each of shape
                (1, C, D, H, W).

        Returns:
            Element-wise mean tensor of shape (1, C, D, H, W).
        """
        return self.combine_iter(iter(predictions))

    def combine_iter(self, predictions: Iterable[torch.Tensor]) -> torch.Tensor:
        """Average predictions in their original order with one accumulator.

        Release each input before requesting the next one, so generators can
        discard completed full-volume TTA and model predictions immediately.
        """
        mean_prediction = None
        count = 0
        for prediction in predictions:
            if mean_prediction is None:
                mean_prediction = torch.zeros_like(prediction)
            mean_prediction += prediction
            count += 1
            del prediction
        if mean_prediction is None:
            raise ValueError("MeanEnsembler requires at least one prediction.")
        mean_prediction /= count
        return mean_prediction

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}')"
