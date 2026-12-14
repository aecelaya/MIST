"""Tests for the Predictor class."""

import weakref

import pytest
import torch

from mist.inference.predictor import Predictor


class DummyInferer:
    """Dummy inferer that returns the model's output."""

    def __call__(self, image: torch.Tensor, model):
        return model(image)


class DummyEnsembler:
    """Dummy ensembler that averages predictions."""

    def __call__(self, predictions):
        return sum(predictions) / len(predictions)


class DummyTransform:
    """Dummy TTA transform that adds and subtracts 1."""

    def __init__(self):
        self.name = "dummy"

    def __call__(self, image: torch.Tensor):
        return image + 1

    def inverse(self, prediction: torch.Tensor):
        return prediction - 1


class IdentityTransform:
    """TTA transform that passes images and predictions through unchanged."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _make_predictor(**overrides):
    """Build a Predictor with sensible defaults, allowing per-test overrides."""
    defaults = dict(
        models=[lambda x: x],
        inferer=DummyInferer(),
        ensembler=DummyEnsembler(),
        tta_transforms=[IdentityTransform()],
        device="cpu",
    )
    defaults.update(overrides)
    return Predictor(**defaults)


# =====================
# Existing / basic tests
# =====================


def test_predictor_basic_flow():
    """One model, one transform: result equals transform ∘ model ∘ inverse."""
    # image=1 → +1 → *2 → -1 = 2 (forward:+1, model:*2, inverse:-1 → net +2)
    image = torch.ones(1, 1, 4, 4, 4)
    predictor = _make_predictor(
        models=[lambda x: x * 2],
        tta_transforms=[DummyTransform()],
    )
    prediction = predictor(image)
    assert torch.allclose(prediction, image + 2)


def test_predictor_multiple_models_and_tta():
    """Two models and two transforms are all ensembled correctly."""
    image = torch.ones(1, 1, 4, 4, 4)

    class AddOne:
        def __call__(self, x):
            return x + 1

        def inverse(self, x):
            return x - 1

    predictor = _make_predictor(
        models=[lambda x: x + 2, lambda x: x * 3],
        tta_transforms=[IdentityTransform(), AddOne()],
    )
    # model1 on identity: 1+2=3; model1 on AddOne: (1+1+2)-1=3 → ensemble 3
    # model2 on identity: 1*3=3; model2 on AddOne: (1+1)*3-1=5 → ensemble 4
    # final ensemble: (3+4)/2 = 3.5
    prediction = predictor(image)
    assert torch.allclose(prediction, torch.full_like(image, 3.5))


# =====================
# New behavioral tests
# =====================


def test_predictor_moves_image_to_device():
    """Predictor calls .to(device) on the input before inference."""
    received_devices = []

    class DeviceTrackingInferer:
        def __call__(self, image, model):
            received_devices.append(str(image.device))
            return model(image)

    predictor = _make_predictor(
        inferer=DeviceTrackingInferer(),
        device="cpu",
    )
    predictor(torch.ones(1, 1, 4, 4, 4))
    assert received_devices == ["cpu"]


def test_predictor_transform_and_inverse_both_called():
    """Each TTA transform's forward and inverse are called once per model."""
    forward_calls, inverse_calls = [], []

    class TrackingTransform:
        def __call__(self, x):
            forward_calls.append(1)
            return x

        def inverse(self, x):
            inverse_calls.append(1)
            return x

    predictor = _make_predictor(tta_transforms=[TrackingTransform()])
    predictor(torch.ones(1, 1, 4, 4, 4))

    assert len(forward_calls) == 1
    assert len(inverse_calls) == 1


def test_predictor_inferer_receives_transformed_image():
    """The inferer sees the augmented image, not the original."""
    received = []

    class RecordingInferer:
        def __call__(self, image, model):
            received.append(image.clone())
            return model(image)

    class AddTwo:
        def __call__(self, x):
            return x + 2

        def inverse(self, x):
            return x - 2

    image = torch.zeros(1, 1, 4, 4, 4)
    predictor = _make_predictor(
        inferer=RecordingInferer(),
        tta_transforms=[AddTwo()],
    )
    predictor(image)

    assert torch.allclose(received[0], torch.full_like(image, 2.0))


def test_predictor_multiple_transforms_calls_inferer_once_each():
    """With N transforms, the inferer is called N times per model."""
    call_count = [0]

    class CountingInferer:
        def __call__(self, image, model):
            call_count[0] += 1
            return model(image)

    n_transforms = 3
    predictor = _make_predictor(
        inferer=CountingInferer(),
        tta_transforms=[IdentityTransform() for _ in range(n_transforms)],
    )
    predictor(torch.ones(1, 1, 4, 4, 4))

    assert call_count[0] == n_transforms


def test_predictor_multiple_models_all_contribute_to_ensemble():
    """With M models, the ensembler is called M+1 times (once per model + final)."""
    ensembler_calls = [0]

    class CountingEnsembler:
        def __call__(self, predictions):
            ensembler_calls[0] += 1
            return sum(predictions) / len(predictions)

    n_models = 3
    predictor = _make_predictor(
        models=[lambda x: x for _ in range(n_models)],
        ensembler=CountingEnsembler(),
    )
    predictor(torch.ones(1, 1, 4, 4, 4))

    # M calls (one per model's TTA ensemble) + 1 final ensemble call.
    assert ensembler_calls[0] == n_models + 1


def test_predictor_model_exception_propagates():
    """A RuntimeError raised inside a model is not swallowed."""

    def bad_model(_):
        raise RuntimeError("model exploded")

    predictor = _make_predictor(models=[bad_model])

    with pytest.raises(RuntimeError, match="model exploded"):
        predictor(torch.ones(1, 1, 4, 4, 4))


def test_predictor_default_device_is_cpu_without_cuda(monkeypatch):
    """When no device is given and CUDA is unavailable, device defaults to CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    predictor = Predictor(
        models=[lambda x: x],
        inferer=DummyInferer(),
        ensembler=DummyEnsembler(),
        tta_transforms=[IdentityTransform()],
    )
    assert predictor.device == "cpu"


def test_predictor_use_amp_defaults_to_false():
    """use_amp defaults to False when not specified."""
    predictor = _make_predictor()
    assert predictor.use_amp is False


def test_predictor_use_amp_resolved_against_hardware(monkeypatch):
    """use_amp=True is honored on BF16-capable hardware and downgraded otherwise."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0))
    assert _make_predictor(use_amp=True).use_amp is True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.warns(UserWarning, match="BF16"):
        assert _make_predictor(use_amp=True).use_amp is False


def test_predictor_use_amp_calls_autocast_when_cuda_available(monkeypatch):
    """use_amp=True with BF16-capable CUDA enters torch.autocast."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0))

    entered = []

    class _FakeAutocast:
        def __enter__(self):
            entered.append(True)
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(torch, "autocast", lambda **_: _FakeAutocast())

    predictor = _make_predictor(use_amp=True)
    predictor(torch.ones(1, 1, 4, 4, 4))

    assert entered, "torch.autocast context should have been entered"


def test_predictor_use_amp_skips_autocast_when_cuda_unavailable(monkeypatch):
    """use_amp=True without CUDA does not enter torch.autocast."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    autocast_entered = []

    class _FakeAutocast:
        def __enter__(self):
            autocast_entered.append(True)
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(torch, "autocast", lambda **_: _FakeAutocast())

    # Requesting AMP without a CUDA device downgrades to FP32 and warns.
    with pytest.warns(UserWarning, match="BF16"):
        predictor = _make_predictor(use_amp=True)
    predictor(torch.ones(1, 1, 4, 4, 4))

    assert not autocast_entered, "torch.autocast should not be entered without CUDA"


def test_predictor_use_amp_false_skips_autocast(monkeypatch):
    """use_amp=False never enters torch.autocast even when CUDA is available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    autocast_entered = []

    class _FakeAutocast:
        def __enter__(self):
            autocast_entered.append(True)
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(torch, "autocast", lambda **_: _FakeAutocast())

    predictor = _make_predictor(use_amp=False)
    predictor(torch.ones(1, 1, 4, 4, 4))

    assert not autocast_entered, "torch.autocast should not be entered when use_amp=False"


def test_predictor_holds_each_flip_on_the_cpu():
    """Results leave the GPU as they finish, so flips and folds don't pile up there."""
    seen = []

    class RecordingEnsembler:
        def __call__(self, predictions):
            seen.extend(p.device.type for p in predictions)
            return predictions[0]

    class FakeInferer:
        def __call__(self, image, model):
            return torch.zeros_like(image)

    predictor = Predictor(
        models=[lambda x: x, lambda x: x],
        inferer=FakeInferer(),
        ensembler=RecordingEnsembler(),
        tta_transforms=[IdentityTransform(), IdentityTransform()],
        device="cpu",
    )
    predictor(torch.zeros(1, 1, 2, 2, 2))
    assert seen and set(seen) == {"cpu"}


def test_predictor_releases_inferer_output_before_next_tta(monkeypatch):
    """A CPU copy must not leave the previous device output alive."""
    references = []

    class LifetimeInferer:
        def __call__(self, image, model):
            assert all(reference() is None for reference in references)
            output = torch.zeros_like(image)
            references.append(weakref.ref(output))
            return output

    # Simulate the separate allocation made when transferring a CUDA result.
    monkeypatch.setattr(torch.Tensor, "cpu", lambda tensor: tensor.clone())
    predictor = _make_predictor(
        inferer=LifetimeInferer(),
        tta_transforms=[IdentityTransform(), IdentityTransform(), IdentityTransform()],
    )
    predictor(torch.zeros(1, 1, 2, 2, 2))
    assert all(reference() is None for reference in references)


def test_predictor_mean_preserves_all_flips_and_model_averaging():
    """Streaming must preserve the original probability-averaging semantics."""
    from mist.inference.ensemblers.mean import MeanEnsembler
    from mist.inference.tta.strategies import get_strategy

    torch.manual_seed(12)
    image = torch.randn(1, 1, 6, 7, 8)
    models = [torch.nn.Conv3d(1, 3, 3, padding=1).eval() for _ in range(2)]

    class ProbabilityInferer:
        def __call__(self, image, model):
            return model(image).softmax(1)

    transforms = get_strategy("all_flips")()
    inferer = ProbabilityInferer()
    with torch.inference_mode():
        expected = torch.stack(
            [
                torch.stack(
                    [
                        transform.inverse(inferer(transform(image), model))
                        for transform in transforms
                    ]
                ).mean(0)
                for model in models
            ]
        ).mean(0)
        actual = _make_predictor(
            models=models,
            inferer=inferer,
            ensembler=MeanEnsembler(),
            tta_transforms=transforms,
        )(image)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
