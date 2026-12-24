"""Unit tests for Patch3DTrainer."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
import torch
from torch import nn

from mist.data_loading import augmentation
from mist.data_loading import generic_loader as dl
from mist.loss_functions.losses.dice import DiceLoss

# MIST imports.
from mist.training.trainers import base_trainer as bt
from mist.training.trainers.patch_3d_trainer import Patch3DTrainer


class DummyIter:
    """Simple iterator with .next()[0] and .reset()."""

    def __init__(self, batch: dict[str, torch.Tensor], steps: int):
        """Initialize the iterator.

        Args:
            batch: Single batch to return each time.
            steps: How many steps before wrapping around.
        """
        self._batch = batch
        self._steps = max(0, int(steps))
        self._i = 0

    def next(self) -> tuple[dict[str, torch.Tensor]]:
        """Return a batch and advance the internal counter."""
        if self._i >= self._steps:
            self._i = 0
        self._i += 1
        return (self._batch,)

    def reset(self) -> None:
        """Reset the internal step counter."""
        self._i = 0


class DummyModel(nn.Module):
    """Tiny model that returns dict outputs with 'prediction'."""

    def __init__(self) -> None:
        """Initialize a single linear layer."""
        super().__init__()
        self.fc = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward that mimics MIST dict outputs."""
        pred = self.fc(x)
        return {"prediction": pred, "deep_supervision": None}


@pytest.mark.parametrize("amp", [False, True])
def test_training_step_includes_learned_octree_policy_loss(monkeypatch, amp):
    from mist.models.model_registry import get_model_from_registry
    from mist.utils import hardware

    monkeypatch.setattr(
        hardware, "autocast_context",
        lambda enabled: torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled is True),
    )
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        model = get_model_from_registry(
            "octree-adaptive", in_channels=1, out_channels=3, patch_size=[32] * 3,
            dim=48, heads=4, depth=1, coarse=16, tokenizer_width=4,
            train_frac_range=None, indicator="learned", indicator_width=8,
            learned_merge_threshold=None,
        ).train()
        trainer = object.__new__(Patch3DTrainer)
        trainer.config = {"training": {"amp": amp, "grad_clip_norm": 100.0}}
        state = {
            "model": model, "optimizer": torch.optim.SGD(model.parameters(), lr=0),
            "loss_function": lambda y_pred, **_: y_pred.sum() * 0,
            "alpha": None, "grad_scaler": torch.amp.GradScaler("cpu", enabled=False),
        }
        batch = {
            "image": torch.randn(1, 1, 32, 32, 32),
            "label": torch.zeros(1, 1, 32, 32, 32, dtype=torch.long),
        }
        batch["label"][:, :, 8:24, 8:24, 8:24] = 2
        loss = trainer.training_step(state=state, data=batch)
        assert torch.isfinite(loss) and loss > 0
        assert model.learned_indicator.split.weight.grad.abs().sum() > 0
        assert model.learned_indicator.merge[-1].weight.grad.abs().sum() > 0
    finally:
        torch.set_num_threads(previous_threads)


@contextmanager
def no_op_autocast() -> Any:
    """CPU-safe replacement for torch.autocast."""
    yield


@pytest.fixture(autouse=True)
def patch_cuda(monkeypatch):
    """Pretend CUDA exists and make .to(...) a no-op (CPU-only tests)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (8, 0), raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1, raising=False)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _i: None, raising=False)
    monkeypatch.setattr(nn.Module, "to", lambda self, *a, **k: self, raising=False)


@pytest.fixture
def tmp_pipeline(tmp_path):
    """Create minimal results/numpy directories with required files."""
    results = tmp_path / "results"
    numpy_dir = tmp_path / "numpy"
    (results / "models").mkdir(parents=True)
    (results / "logs").mkdir(parents=True)
    numpy_dir.mkdir(parents=True)

    # train_paths.csv.
    df = pd.DataFrame({"id": ["p0", "p1"], "fold": [0, 1]})
    df.to_csv(results / "train_paths.csv", index=False)

    # Config with sections used by Patch3DTrainer.
    cfg = {
        "dataset_info": {"labels": [0, 1, 2]},
        "spatial_config": {
            "patch_size": [32, 32, 32],
            "target_spacing": [1.0, 1.0, 1.0],
        },
        "model": {"architecture": "nnunet", "params": {}},
        "training": {
            "seed": 42,
            "nfolds": 5,
            "folds": [0, 1, 2, 3, 4],
            "val_percent": 0.0,
            "epochs": 1000,
            "min_steps_per_epoch": 250,
            "batch_size_per_gpu": 2,
            "foreground_prob": 0.6,
            "loss": {
                "name": "dice_ce",
                "composite_loss_weighting": None,
            },
            "optimizer": "adam",
            "learning_rate": 0.001,
            "lr_scheduler": "cosine",
            "l2_penalty": 0.00001,
            "amp": True,
            "oversampling": 0.6,
            "augmentation": {
                "enabled": True,
                "transforms": {
                    "flips": True,
                    "zoom": True,
                    "noise": True,
                    "blur": True,
                    "brightness": True,
                    "contrast": True,
                },
            },
            "hardware": {
                "num_gpus": 2,
                "num_cpu_workers": 8,
                "master_addr": "localhost",
                "master_port": 12345,
                "communication_backend": "nccl",
                "data_loader": "generic",
            },
        },
        "inference": {
            "inferer": {
                "name": "sliding_window",
                "params": {"patch_blend_mode": "gaussian", "patch_overlap": 0.5},
            },
        },
    }
    (results / "config.json").write_text(json.dumps(cfg))
    return results, numpy_dir


@pytest.fixture
def mist_args(tmp_pipeline):
    """Return a CLI-like namespace for the trainer."""
    results, numpy_dir = tmp_pipeline
    return SimpleNamespace(
        results=str(results),
        numpy=str(numpy_dir),
        model=None,
        patch_size=None,
        pocket=False,
        folds=None,
        epochs=None,
        batch_size_per_gpu=None,
        loss=None,
        use_dtms=False,
        composite_loss_weighting=None,
        optimizer=None,
        l2_penalty=None,
        learning_rate=None,
        lr_scheduler=None,
        val_percent=None,
    )


@pytest.fixture(autouse=True)
def patch_utils(monkeypatch, tmp_pipeline):
    """Stub out get_npy_paths and align nfolds with the tiny test dataset."""
    # 1) Make nfolds consistent with train_paths.csv (ids p0,p1 -> folds {0,1}).
    results, _ = tmp_pipeline
    cfg_path = Path(results) / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["training"]["nfolds"] = 2
    cfg["training"]["folds"] = [0, 1]
    cfg_path.write_text(json.dumps(cfg))

    # 2) Stub training_utils.get_npy_paths so it doesn't require files to exist.
    def fake_get_npy_paths(data_dir, patient_ids, **kwargs):
        base = Path(data_dir).expanduser().resolve()
        return [str((base / f"{pid}.npy").resolve()) for pid in patient_ids]

    monkeypatch.setattr(bt.training_utils, "get_npy_paths", fake_get_npy_paths)


def test_build_dataloaders_passes_expected_args(tmp_pipeline, mist_args, monkeypatch):
    """Test build_dataloaders forwards the correct arguments to the loader."""
    # Capture calls.
    captured = {}

    def fake_get_training_dataset(**kwargs: Any) -> DummyIter:
        """Capture training args and return a dummy iterator."""
        captured["train"] = kwargs
        batch = {"image": torch.zeros(1, 4), "label": torch.zeros(1, 4)}
        return DummyIter(batch, steps=2)

    def fake_get_validation_dataset(**kwargs: Any) -> DummyIter:
        """Capture validation args and return a dummy iterator."""
        captured["val"] = kwargs
        batch = {"image": torch.zeros(1, 4), "label": torch.zeros(1, 4)}
        return DummyIter(batch, steps=1)

    monkeypatch.setattr(dl, "get_training_dataset", fake_get_training_dataset)
    monkeypatch.setattr(dl, "get_validation_dataset", fake_get_validation_dataset)

    # Trainer instance (BaseTrainer __init__ will read config & set folds).
    t = Patch3DTrainer(mist_args)

    # Fold data we pass directly (use keys expected by Patch3DTrainer).
    fold_data = {
        "train_images": ["images/p0.npy", "images/p2.npy"],
        "train_labels": ["labels/p0.npy", "labels/p2.npy"],
        "train_dtms": None,
        "val_images": ["images/p1.npy"],
        "val_labels": ["labels/p1.npy"],
    }

    train_loader, val_loader = t.build_dataloaders(fold_data, rank=0, world_size=1)
    # The training loader is wrapped so batches are augmented on the device.
    assert isinstance(train_loader, augmentation.AugmentedIterator)
    assert isinstance(val_loader, DummyIter)

    # Check a few key args.
    tr = captured["train"]
    patch_size = t.config["spatial_config"]["patch_size"]
    assert tr["extract_patches"] is True
    assert tr["batch_size"] == t.config["training"]["batch_size_per_gpu"]
    assert tr["roi_size"] == patch_size
    assert tr["rank"] == 0 and tr["world_size"] == 1
    assert tr["patch_margin"] == augmentation.spatial_margin(
        patch_size, augmentation.AugmentationSettings()
    )
    assert not any(key.startswith("use_") for key in tr)

    vl = captured["val"]
    assert vl["rank"] == 0 and vl["world_size"] == 1
    assert "image_paths" in vl and "label_paths" in vl


def test_build_dataloaders_without_augmentation_returns_plain_loader(
    tmp_pipeline, mist_args, monkeypatch
):
    """With augmentation disabled, the loader is unwrapped and uncropped."""
    captured = {}

    def fake_get_training_dataset(**kwargs: Any) -> DummyIter:
        captured["train"] = kwargs
        return DummyIter({"image": torch.zeros(1, 4), "label": torch.zeros(1, 4)}, steps=2)

    monkeypatch.setattr(dl, "get_training_dataset", fake_get_training_dataset)
    monkeypatch.setattr(dl, "get_validation_dataset", lambda **kwargs: None)

    t = Patch3DTrainer(mist_args)
    t.config["training"]["augmentation"]["enabled"] = False
    fold_data = {
        "train_images": ["images/p0.npy"],
        "train_labels": ["labels/p0.npy"],
        "train_dtms": None,
        "val_images": ["images/p1.npy"],
        "val_labels": ["labels/p1.npy"],
    }
    train_loader, _ = t.build_dataloaders(fold_data, rank=0, world_size=1)
    assert isinstance(train_loader, DummyIter)
    assert captured["train"]["patch_margin"] == (0, 0, 0)


@pytest.mark.parametrize("amp_enabled", [False, True])
def test_training_step_uses_amp_context_when_configured(
    tmp_pipeline,
    mist_args,
    monkeypatch,
    amp_enabled,
):
    """training_step enters torch.autocast(bfloat16) iff training.amp is True."""
    t = Patch3DTrainer(mist_args)
    t.config["training"]["amp"] = amp_enabled

    model = DummyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    step_calls = {"count": 0}
    _orig_step = opt.step

    def _spy_step(*args, **kwargs):
        step_calls["count"] += 1
        return _orig_step(*args, **kwargs)

    monkeypatch.setattr(opt, "step", _spy_step)

    called = {}

    def fake_criterion(*, y_true, y_pred, y_supervision, alpha, dtm):
        called["y_true"] = y_true
        called["y_pred"] = y_pred
        called["alpha"] = alpha
        return (y_pred - y_true).pow(2).mean()

    autocast_entered = []

    class _FakeAutocast:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            autocast_entered.append(self.kwargs)
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(torch, "autocast", _FakeAutocast)

    state = {
        "model": model,
        "optimizer": opt,
        "loss_function": fake_criterion,
        "composite_loss_weighting": None,
        "grad_scaler": torch.amp.GradScaler("cpu", enabled=False),
        "epoch": 0,
        "global_step": 0,
        "alpha": 0.5,
    }
    batch = {
        "image": torch.zeros(2, 4, dtype=torch.float32),
        "label": torch.zeros(2, 4, dtype=torch.float32),
        "dtm": None,
    }

    loss = t.training_step(state=state, data=batch)

    assert isinstance(loss, torch.Tensor)
    assert "y_pred" in called and "y_true" in called
    assert called["alpha"] == 0.5
    assert step_calls["count"] == 1

    if amp_enabled:
        assert len(autocast_entered) == 1
        assert autocast_entered[0]["dtype"] == torch.bfloat16
    else:
        assert len(autocast_entered) == 0


def test_training_step_parameters_updated_after_step(tmp_pipeline, mist_args):
    """Model parameters change after a training step with non-zero gradient."""
    t = Patch3DTrainer(mist_args)
    t.config["training"]["amp"] = False
    model = DummyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    params_before = [p.clone() for p in model.parameters()]

    def real_criterion(**kwargs):
        return (kwargs["y_pred"] - kwargs["y_true"]).pow(2).mean()

    state = {
        "model": model,
        "optimizer": opt,
        "loss_function": real_criterion,
        "composite_loss_weighting": None,
        "grad_scaler": torch.amp.GradScaler("cpu", enabled=False),
        "epoch": 0,
        "alpha": 0.5,
    }
    batch = {
        "image": torch.randn(1, 4),
        "label": torch.randn(1, 4),
        "dtm": None,
    }
    t.training_step(state=state, data=batch)

    params_after = list(model.parameters())
    assert any(
        not torch.equal(before, after) for before, after in zip(params_before, params_after)
    ), "Model parameters should change after a training step"


@patch("mist.training.trainers.patch_3d_trainer.predict_with_fallback")
def test_validation_step_calls_sliding_window_and_validation_loss(
    mock_swi,
    tmp_pipeline,
    mist_args,
):
    """Validate sliding-window inference wiring and validation loss usage.

    Ensures:
      - Sliding window inference is called with expected keyword arguments.
      - The model instance is passed as the `predictor`.
      - The ROI size and overlap come from the trainer config.
      - Validation Dice is scored in FP32 on CPU.
    """
    t = Patch3DTrainer(mist_args)
    t.config["training"]["amp"] = False
    model = DummyModel()

    prediction = torch.randn(1, 3, 5, 6, 7, dtype=torch.bfloat16)
    mock_swi.return_value = prediction

    # Exercise the actual Dice preprocessing, and verify its device and dtype.
    captured = {}
    criterion = DiceLoss(exclude_background=True)
    original_preprocess = criterion.preprocess

    def preprocess(y_true, y_pred):
        captured["label_device"] = y_true.device.type
        captured["prediction_device"] = y_pred.device.type
        captured["prediction_dtype"] = y_pred.dtype
        return original_preprocess(y_true, y_pred)

    criterion.preprocess = preprocess
    t.validation_loss = criterion
    state = {"model": model}
    batch = {
        "image": torch.ones(1, 1, 5, 6, 7),
        "label": torch.zeros(1, 1, 5, 6, 7, dtype=torch.uint8),
    }

    # Run validation step.
    val_loss = t.validation_step(state=state, data=batch)

    # Basic assertions.
    assert isinstance(val_loss, torch.Tensor)

    # Check the patched SWI was called exactly once with expected kwargs.
    mock_swi.assert_called_once()
    kwargs = mock_swi.call_args.kwargs
    assert torch.equal(kwargs["inputs"], batch["image"])
    assert kwargs["roi_size"] == t.config["spatial_config"]["patch_size"]
    expected_overlap = t.config["inference"]["inferer"]["params"]["patch_overlap"]
    assert kwargs["overlap"] == pytest.approx(expected_overlap)
    expected_sw_batch_size = 2 * t.config["training"]["batch_size_per_gpu"]
    assert kwargs["sw_batch_size"] == expected_sw_batch_size
    assert kwargs["predictor"] is model
    assert kwargs["device"] == batch["image"].device

    assert captured == {
        "label_device": "cpu",
        "prediction_device": "cpu",
        "prediction_dtype": torch.float32,
    }
    torch.testing.assert_close(val_loss, criterion(batch["label"], prediction.float()))
    assert val_loss.device == batch["image"].device


@patch("mist.training.trainers.patch_3d_trainer.predict_with_fallback")
def test_validation_step_uses_autocast_when_amp_enabled(
    mock_swi, tmp_pipeline, mist_args, monkeypatch
):
    """validation_step enters torch.autocast(bfloat16) when training.amp=True."""
    t = Patch3DTrainer(mist_args)
    t.config["training"]["amp"] = True
    model = DummyModel()
    mock_swi.return_value = torch.zeros(1, 3, 5, 6, 7)

    autocast_entered = []

    class _FakeAutocast:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            autocast_entered.append(self.kwargs)
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(torch, "autocast", _FakeAutocast)

    t.validation_step(
        state={"model": model},
        data={
            "image": torch.ones(1, 1, 5, 6, 7),
            "label": torch.zeros(1, 1, 5, 6, 7, dtype=torch.uint8),
        },
    )

    assert len(autocast_entered) == 1
    assert autocast_entered[0]["dtype"] == torch.bfloat16


@patch("mist.training.trainers.patch_3d_trainer.predict_with_fallback")
def test_validation_step_no_autocast_when_amp_disabled(
    mock_swi, tmp_pipeline, mist_args, monkeypatch
):
    """validation_step does not enter torch.autocast when training.amp=False."""
    t = Patch3DTrainer(mist_args)
    t.config["training"]["amp"] = False
    model = DummyModel()
    mock_swi.return_value = torch.zeros(1, 3, 5, 6, 7)

    autocast_entered = []

    class _FakeAutocast:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            autocast_entered.append(True)
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(torch, "autocast", _FakeAutocast)

    t.validation_step(
        state={"model": model},
        data={
            "image": torch.ones(1, 1, 5, 6, 7),
            "label": torch.zeros(1, 1, 5, 6, 7, dtype=torch.uint8),
        },
    )

    assert not autocast_entered, "autocast should not be entered when amp=False"


def test_fp16_training_step_scales_gradients_and_computes_the_loss_in_fp32(
    tmp_pipeline, mist_args, monkeypatch
):
    """In FP16, the loss gets FP32 outputs outside autocast, and the scaler steps."""
    t = Patch3DTrainer(mist_args)
    t.config["training"]["amp"] = "fp16"
    model = DummyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    inside = {"autocast": False}

    class _FakeAutocast:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            inside["autocast"] = True
            return self

        def __exit__(self, *_):
            inside["autocast"] = False
            return False

    monkeypatch.setattr(torch, "autocast", _FakeAutocast)

    seen = {}

    def criterion(*, y_true, y_pred, y_supervision, alpha, dtm):
        seen["inside_autocast"] = inside["autocast"]
        seen["dtype"] = y_pred.dtype
        return (y_pred - y_true).pow(2).mean()

    calls = []

    class _FakeScaler:
        def scale(self, loss):
            calls.append("scale")
            return loss

        def unscale_(self, optimizer):
            calls.append("unscale")

        def step(self, optimizer):
            calls.append("step")
            optimizer.step()

        def update(self):
            calls.append("update")

    model.forward = lambda x: {"prediction": model.fc(x).half(), "deep_supervision": None}
    state = {
        "model": model,
        "optimizer": opt,
        "loss_function": criterion,
        "grad_scaler": _FakeScaler(),
        "alpha": 0.5,
    }
    batch = {"image": torch.randn(2, 4), "label": torch.randn(2, 4), "dtm": None}

    t.training_step(state=state, data=batch)

    assert seen == {"inside_autocast": False, "dtype": torch.float32}
    assert calls == ["scale", "unscale", "step", "update"]


@pytest.mark.parametrize(
    ("training", "expected"),
    [
        ({"foreground_prob": 0.3}, 0.3),
        ({"dali_foreground_prob": 0.4}, 0.4),  # The MIST 2.x name.
        ({"foreground_prob": 0.3, "dali_foreground_prob": 0.4}, 0.3),
        ({}, 0.6),
    ],
)
def test_foreground_prob_reads_the_2x_name(training, expected):
    """Configs from MIST 2.x keep their foreground oversampling rate."""
    from mist.training.trainers.patch_3d_trainer import foreground_prob

    assert foreground_prob(training) == expected
