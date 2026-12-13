"""Memory-bounded, numerically equivalent mean ensembling."""

import weakref

import pytest
import torch

from mist.inference.ensemblers.mean import MeanEnsembler


def test_streamed_mean_releases_consumed_predictions():
    """The mean retains its accumulator, rather than every input volume."""
    reference = None

    def predictions():
        nonlocal reference
        for value in range(8):
            assert reference is None or reference() is None
            prediction = torch.full((1, 4, 3, 4, 5), float(value))
            reference = weakref.ref(prediction)
            yield prediction
            del prediction

    actual = MeanEnsembler().combine_iter(predictions())
    torch.testing.assert_close(actual, torch.full_like(actual, 3.5), rtol=0, atol=0)
    assert reference() is None


def test_streamed_mean_matches_original_order_and_preserves_inputs():
    torch.manual_seed(23)
    predictions = [torch.rand(1, 4, 3, 4, 5) for _ in range(8)]
    copies = [prediction.clone() for prediction in predictions]
    expected = torch.zeros_like(predictions[0])
    for prediction in predictions:
        expected += prediction
    expected /= len(predictions)
    actual = MeanEnsembler().combine_iter(iter(predictions))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for prediction, original in zip(predictions, copies, strict=True):
        torch.testing.assert_close(prediction, original, rtol=0, atol=0)


def test_streamed_mean_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one prediction"):
        MeanEnsembler().combine_iter(iter(()))
