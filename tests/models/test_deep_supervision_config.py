"""Exercise configurable deep supervision through real models and saved configs."""

import json

import pytest
import torch

from mist.analyze_data.analyzer_utils import build_base_config
from mist.loss_functions.deep_supervision_wrapper import DeepSupervisionLoss
from mist.loss_functions.loss_registry import get_loss
from mist.models.model_loader import load_model_from_config
from mist.models.model_registry import get_model_from_registry

MODELS = [
    "nnunet",
    "nnunet-pocket",
    "nnunet-res",
    "nnunet-res-pocket",
    "nnunet-plain",
    "nnunet-plain-pocket",
    "resenc",
    "resenc-pocket",
    "mednext-small",
    "mednext-base",
    "mednext-medium",
    "mednext-large",
    "fmgnet",
    "wnet",
]
FAMILIES = [
    "nnunet-pocket",
    "nnunet-plain-pocket",
    "resenc-pocket",
    "mednext-small",
    "fmgnet",
    "wnet",
]


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def config_for(name, **params):
    return {
        "model": {
            "architecture": name,
            "params": {"in_channels": 1, "out_channels": 2, **params},
        },
        "spatial_config": {"patch_size": [32, 32, 32], "target_spacing": [1.0, 1.0, 1.0]},
    }


def build(config):
    return get_model_from_registry(
        config["model"]["architecture"],
        **config["model"]["params"],
        **config["spatial_config"],
    )


def test_analyzed_config_defaults_to_deep_supervision():
    assert build_base_config()["model"]["params"]["use_deep_supervision"] is True


@pytest.mark.parametrize("name", MODELS)
def test_existing_configs_keep_deep_supervision(name):
    model = build(config_for(name))
    # The legacy residual nnU-Net wrapper stores the flag in its inner model.
    network = model.unet if hasattr(model, "unet") else model
    assert network.use_deep_supervision is True


@pytest.mark.parametrize("name", MODELS)
def test_disabled_supervision_trains_without_unused_parameters(name):
    model = build(config_for(name, use_deep_supervision=False)).train()
    image = torch.randn(1, 1, 32, 32, 32)
    labels = torch.randint(0, 2, (1, 1, 32, 32, 32))
    output = model(image)
    assert output["prediction"].shape == (1, 2, 32, 32, 32)
    assert output.get("deep_supervision") is None
    loss = DeepSupervisionLoss(get_loss("dice_ce")(exclude_background=True))(
        labels,
        output["prediction"],
        y_supervision=output.get("deep_supervision"),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert not [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("enabled", [True, False])
def test_saved_config_reloads_training_and_inference(name, enabled, tmp_path):
    config = config_for(name, use_deep_supervision=enabled)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    model = build(config).train()
    image = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        output = model(image)
        assert bool(output.get("deep_supervision")) is enabled
        prediction = model.eval()(image)
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    loaded = load_model_from_config(str(path), json.loads(config_path.read_text())).eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(image), prediction, rtol=0, atol=0)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("invalid", ["false", "true", 0, 1, None])
def test_invalid_boolean_is_rejected(name, invalid):
    with pytest.raises(ValueError, match="use_deep_supervision must be true or false"):
        build(config_for(name, use_deep_supervision=invalid))


@pytest.mark.parametrize("name", ["primus-medium", "swinunetr-small"])
def test_models_without_deep_supervision_accept_bool_and_reject_invalid(name):
    config = config_for(name, use_deep_supervision=True)
    if name.startswith("swinunetr"):
        config["spatial_config"]["patch_size"] = [64, 64, 64]
    assert build(config) is not None
    with pytest.raises(ValueError, match="use_deep_supervision must be true or false"):
        build(config_for(name, use_deep_supervision="false"))
