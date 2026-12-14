"""Validation Dice preserves full-volume math with bounded CPU intermediates."""

import pytest
import torch

from mist.loss_functions.losses.dice import DiceLoss
from mist.loss_functions.validation import cpu_validation_dice


@pytest.mark.parametrize("classes", [2, 3, 4])
@pytest.mark.parametrize("exclude_background", [False, True])
@pytest.mark.parametrize("budget", [128, 16384])
def test_cpu_validation_matches_full_volume_dice(classes, exclude_background, budget):
    generator = torch.Generator().manual_seed(7)
    label = torch.randint(classes, (2, 1, 9, 11, 13), generator=generator)
    prediction = torch.randn(2, classes, 9, 11, 13, generator=generator)
    criterion = DiceLoss(exclude_background=exclude_background)
    expected = criterion(label, prediction)
    actual = cpu_validation_dice(criterion, label, prediction, max_elements=budget)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert actual.device.type == "cpu"


def test_cpu_validation_preserves_absent_classes_and_epsilon():
    label = torch.zeros(1, 1, 8, 9, 10, dtype=torch.uint8)
    prediction = torch.zeros(1, 4, 8, 9, 10)
    prediction[:, 0] = 80
    prediction[:, 1:] = -80
    criterion = DiceLoss(exclude_background=True)
    torch.testing.assert_close(
        cpu_validation_dice(criterion, label, prediction, max_elements=128),
        criterion(label, prediction),
    )


def test_cpu_validation_preserves_input_views_and_cpu_threads():
    label = torch.zeros(1, 1, 9, 11, 13, dtype=torch.uint8)[:, :, ::2]
    prediction = torch.randn(1, 4, 9, 11, 13)[:, :, ::2].requires_grad_()
    original = prediction.detach().clone()
    threads = torch.get_num_threads()
    criterion = DiceLoss(exclude_background=True)
    result = cpu_validation_dice(criterion, label, prediction, max_elements=512)
    assert not result.requires_grad
    assert torch.get_num_threads() == threads
    torch.testing.assert_close(prediction.detach(), original)
    torch.testing.assert_close(result, criterion(label, prediction.detach()), rtol=1e-6, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_gpu_predictions_are_scored_on_cpu_without_volume_gpu_allocation(dtype):
    label = torch.randint(4, (1, 1, 32, 33, 34), device="cuda")
    prediction = torch.randn(1, 4, 32, 33, 34, device="cuda", dtype=dtype)
    criterion = DiceLoss(exclude_background=True)
    expected = criterion(label, prediction.float()).cpu()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    actual = cpu_validation_dice(criterion, label, prediction, max_elements=16384)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    assert extra < 4 * 1024 * 1024
    assert actual.device.type == "cpu"
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)


def test_invalid_validation_inputs_fail_clearly():
    criterion = DiceLoss()
    with pytest.raises(ValueError):
        cpu_validation_dice(
            criterion, torch.zeros(1, 1, 2, 2, 2), torch.zeros(1, 4, 2, 2, 2), max_elements=0
        )
    with pytest.raises(ValueError):
        cpu_validation_dice(criterion, torch.zeros(1, 1, 2, 2, 2), torch.zeros(1, 4, 3, 2, 2))


def test_cpu_threads_are_restored_when_preprocessing_raises(monkeypatch):
    criterion = DiceLoss()
    previous = torch.get_num_threads()
    torch.set_num_threads(8)
    try:

        def fail(*args):
            raise RuntimeError("test failure")

        monkeypatch.setattr(criterion, "preprocess", fail)
        with pytest.raises(RuntimeError, match="test failure"):
            cpu_validation_dice(criterion, torch.zeros(1, 1, 2, 2, 2), torch.zeros(1, 4, 2, 2, 2))
        assert torch.get_num_threads() == 8
    finally:
        torch.set_num_threads(previous)
