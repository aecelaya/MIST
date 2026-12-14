"""FP32 validation avoids one-hot labels without changing squared-Dice math."""

import pytest
import torch

from mist.loss_functions import loss_utils
from mist.loss_functions.losses.dice import DiceLoss
from mist.loss_functions.validation import cpu_validation_dice


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("exclude_background", [False, True])
@pytest.mark.parametrize("scale", [0.01, 1.0, 40.0])
def test_quantized_logits_are_scored_in_fp32(dtype, exclude_background, scale):
    generator = torch.Generator().manual_seed(31)
    label = torch.randint(4, (2, 1, 5, 7, 9), generator=generator)
    prediction = (torch.randn(2, 4, 5, 7, 9, generator=generator) * scale).to(dtype)
    criterion = DiceLoss(exclude_background=exclude_background)
    expected = criterion(label, prediction.float())
    actual = cpu_validation_dice(criterion, label, prediction, max_elements=256)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("exclude_background", [False, True])
@pytest.mark.parametrize("margin", [10.0, 20.0, 80.0])
def test_confident_predictions_preserve_small_squared_errors(exclude_background, margin):
    label = torch.zeros(1, 1, 9, 11, 13, dtype=torch.long)
    label[:, :, 4, 5, 6] = 1
    prediction = torch.full((1, 4, 9, 11, 13), -margin)
    prediction.scatter_(1, label, margin)
    criterion = DiceLoss(exclude_background=exclude_background)
    expected = criterion(label, prediction)
    actual = cpu_validation_dice(criterion, label, prediction, max_elements=256)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-16)


def test_default_validation_does_not_allocate_one_hot(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("one-hot labels must not be allocated")

    monkeypatch.setattr(loss_utils, "get_one_hot", forbidden)
    result = cpu_validation_dice(
        DiceLoss(exclude_background=True),
        torch.zeros(1, 1, 5, 7, 9),
        torch.zeros(1, 4, 5, 7, 9),
        max_elements=128,
    )
    assert torch.isfinite(result)


def test_custom_preprocessing_keeps_existing_behavior():
    criterion = DiceLoss(exclude_background=True)
    preprocess = criterion.preprocess
    calls = []

    def temperature_scaled(label, prediction):
        calls.append(1)
        return preprocess(label, prediction / 2)

    criterion.preprocess = temperature_scaled
    generator = torch.Generator().manual_seed(17)
    label = torch.randint(4, (1, 1, 5, 7, 9), generator=generator)
    prediction = torch.randn(1, 4, 5, 7, 9, generator=generator)
    expected = criterion(label, prediction)
    actual = cpu_validation_dice(criterion, label, prediction, max_elements=128)
    assert len(calls) > 1
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("invalid_label", [-1, 4])
def test_invalid_class_indices_restore_cpu_threads(invalid_label):
    threads = torch.get_num_threads()
    torch.set_num_threads(8)
    try:
        with pytest.raises(RuntimeError):
            cpu_validation_dice(
                DiceLoss(),
                torch.full((1, 1, 2, 2, 2), invalid_label),
                torch.zeros(1, 4, 2, 2, 2),
            )
        assert torch.get_num_threads() == 8
    finally:
        torch.set_num_threads(threads)
