"""Test spatial-order conversion with real networks, losses, and checkpoints."""

import json
from collections import OrderedDict

import pytest
import torch
from torch import nn

from mist.analyze_data.analyzer_utils import build_base_config
from mist.loss_functions.deep_supervision_wrapper import DeepSupervisionLoss
from mist.loss_functions.loss_registry import get_loss
from mist.models.base_model import MISTModel
from mist.models.model_loader import load_model_from_config, load_pretrained_encoder
from mist.models.model_registry import get_model_from_registry, list_registered_models

FAMILIES = [
    "nnunet-pocket",
    "nnunet-plain-pocket",
    "resenc-pocket",
    "mednext-small",
    "fmgnet",
    "wnet",
    "primus-medium",
    "primusv2-small",
    "swinunetr-small",
]
BUILTINS = list_registered_models()


@pytest.fixture(autouse=True)
def single_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def config_for(name, order="zyx"):
    # Noncubic patches expose a missing input or output transpose. Unequal
    # spacing also exercises the adaptive models' internal topology planning.
    patch = [64, 96, 32] if name.startswith("swinunetr") else [32, 48, 16]
    return {
        "model": {
            "architecture": name,
            "params": {
                "in_channels": 1,
                "out_channels": 2,
                "network_spatial_order": order,
            },
        },
        "spatial_config": {"patch_size": patch, "target_spacing": [1.0, 1.5, 3.0]},
    }


def build(config):
    return get_model_from_registry(
        config["model"]["architecture"], **config["model"]["params"], **config["spatial_config"]
    )


def restore(output):
    if isinstance(output, torch.Tensor):
        return output.permute(0, 1, 4, 3, 2).contiguous()
    return {
        "prediction": restore(output["prediction"]),
        "deep_supervision": [restore(x) for x in output["deep_supervision"]]
        if output.get("deep_supervision")
        else None,
    }


def assert_output_equal(actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return
    torch.testing.assert_close(actual["prediction"], expected["prediction"], rtol=0, atol=0)
    assert bool(actual.get("deep_supervision")) == bool(expected.get("deep_supervision"))
    for a, b in zip(
        actual.get("deep_supervision") or [], expected.get("deep_supervision") or [], strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_new_configs_default_to_xyz():
    assert build_base_config()["model"]["params"]["network_spatial_order"] == "xyz"


@pytest.mark.parametrize("name", BUILTINS)
def test_every_builtin_supports_order_without_changing_state_keys(name, monkeypatch):
    # Meta construction covers all size variants without allocating their
    # large weights. Real forward/backward checks below cover every family.
    # Primus and MONAI materialize a short stochastic-depth schedule as a
    # Python list during construction, so keep that schedule on the CPU.
    # Prime PyTorch's DeviceContext constructor set before patching linspace;
    # otherwise the lru_cache would record cpu_linspace instead of the real
    # torch.linspace and break later `with torch.device("meta")` tests.
    with torch.device("meta"):
        torch.empty(0)

    linspace = torch.linspace

    def cpu_linspace(*args, **kwargs):
        return linspace(*args, **{**kwargs, "device": "cpu"})

    monkeypatch.setattr(torch, "linspace", cpu_linspace)
    config = config_for(name)
    with torch.device("meta"):
        candidate = build(config)
        native = build(config_for(name, "xyz"))
    assert candidate.network_spatial_order == "zyx"
    assert type(candidate).forward is MISTModel.forward
    assert set(candidate.state_dict()) == set(native.state_dict())


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("training", [False, True])
def test_real_models_match_explicit_internal_order(name, training, tmp_path):
    config = config_for(name)
    candidate = build(config).train(training)
    internal_config = config_for(name, "xyz")
    internal_config["spatial_config"] = {k: v[::-1] for k, v in config["spatial_config"].items()}
    reference = build(internal_config).train(training)
    reference.load_state_dict(candidate.state_dict(), strict=True)
    patch = config["spatial_config"]["patch_size"]
    image = torch.randn(1, 1, *patch)
    # Reset RNG for architectures with stochastic depth during training.
    torch.manual_seed(123)
    actual = candidate(image)
    torch.manual_seed(123)
    expected = restore(reference(image.permute(0, 1, 4, 3, 2).contiguous()))
    assert_output_equal(actual, expected)
    if training:
        labels = torch.randint(0, 2, (1, 1, *patch))
        criterion = DeepSupervisionLoss(get_loss("dice_ce")(exclude_background=True))
        a_loss = criterion(
            labels, actual["prediction"], y_supervision=actual.get("deep_supervision")
        )
        b_loss = criterion(
            labels, expected["prediction"], y_supervision=expected.get("deep_supervision")
        )
        a_loss.backward()
        b_loss.backward()
        torch.testing.assert_close(a_loss, b_loss, rtol=0, atol=0)
        for (a_name, a), (b_name, b) in zip(
            candidate.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert a_name == b_name
            assert (a.grad is None) == (b.grad is None)
            if a.grad is not None:
                assert torch.isfinite(a.grad).all()
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    else:
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))
        path = tmp_path / "weights.pt"
        torch.save(candidate.state_dict(), path)
        del reference
        loaded = load_model_from_config(str(path), json.loads(config_path.read_text())).eval()
        with torch.no_grad():
            assert_output_equal(loaded(image), actual)


def test_legacy_config_keeps_original_forward_and_checkpoint():
    config = config_for("resenc-pocket", "xyz")
    del config["model"]["params"]["network_spatial_order"]
    legacy = build(config).eval()
    explicit = build(config_for("resenc-pocket", "xyz")).eval()
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    image = torch.randn(1, 1, *config["spatial_config"]["patch_size"])
    with torch.no_grad():
        assert_output_equal(legacy(image), explicit(image))


@pytest.mark.parametrize("invalid", [None, True, False, 0, "XYZ", "zy", "yxz"])
def test_invalid_order_is_rejected(invalid):
    with pytest.raises(ValueError, match="network_spatial_order"):
        build(config_for("resenc-pocket", invalid))


def test_custom_models_cannot_silently_ignore_zyx(monkeypatch):
    from mist.models.model_registry import MODEL_REGISTRY

    class LegacyModel(MISTModel):
        def get_encoder_state_dict(self):
            return OrderedDict()

        def forward(self, x):
            return x

    monkeypatch.setitem(MODEL_REGISTRY, "legacy-spatial-test", lambda **kwargs: LegacyModel())
    assert isinstance(build(config_for("legacy-spatial-test", "xyz")), LegacyModel)
    with pytest.raises(ValueError, match="forward_network"):
        build(config_for("legacy-spatial-test", "zyx"))


def test_spatial_conversion_compiles_for_training_and_inference():
    # A small genuine MISTModel isolates the shared boundary's fullgraph
    # compatibility without compiling every large architecture in the suite.
    class SmallModel(MISTModel):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(1, 2, 3, padding=1)

        def get_encoder_state_dict(self):
            return OrderedDict(self.state_dict())

        def forward_network(self, x):
            output = self.conv(x)
            if self.training:
                return {"prediction": output, "deep_supervision": (output[:, :, ::2, ::2, ::2],)}
            return output

    model = SmallModel()
    model.network_spatial_order = "zyx"
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    image = torch.randn(1, 1, 8, 12, 16)
    assert_output_equal(compiled(image), model(image))
    loss = compiled(image)["prediction"].square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    assert_output_equal(compiled(image), model(image))


def test_non_mist_model_cannot_use_zyx(monkeypatch):
    from mist.models.model_registry import MODEL_REGISTRY

    class PlainModule(nn.Module):
        def forward(self, x):
            return x

    monkeypatch.setitem(MODEL_REGISTRY, "plain-module-test", lambda **kwargs: PlainModule())
    assert isinstance(build(config_for("plain-module-test", "xyz")), PlainModule)
    with pytest.raises(ValueError, match="inherit MISTModel"):
        build(config_for("plain-module-test", "zyx"))


@pytest.mark.parametrize(
    "bad_spatial", ["auto", 32, [32, 32], {1, 2, 3}, {"x": 32, "y": 32, "z": 32}]
)
def test_invalid_spatial_values_under_zyx_raise_value_error(bad_spatial):
    config = config_for("resenc-pocket", "zyx")
    config["spatial_config"]["patch_size"] = bad_spatial
    with pytest.raises(ValueError, match="three XYZ values"):
        build(config)


def test_zyx_patch_size_error_mentions_xyz_config():
    config = config_for("primus-medium", "zyx")
    config["spatial_config"]["patch_size"] = [32, 32, 30]
    with pytest.raises(ValueError, match=r"XYZ \[32, 32, 30\]"):
        build(config)


def test_primus_zyx_adapts_cubic_pretrained_pos_embed(tmp_path):
    source = build(
        {
            "model": {
                "architecture": "primusv2-small",
                "params": {"in_channels": 1, "out_channels": 2, "network_spatial_order": "zyx"},
            },
            "spatial_config": {"patch_size": [32, 32, 32], "target_spacing": [1.0, 1.0, 1.0]},
        }
    )
    weights_path = tmp_path / "primus_zyx.pt"
    torch.save(source.get_encoder_state_dict(), weights_path)

    target = build(config_for("primusv2-small", "zyx"))
    assert target.grid_shape == (2, 6, 4)  # ZYX of [32, 48, 16] // 8
    loaded, summary = load_pretrained_encoder(target, str(weights_path))
    assert not summary["skipped"]
    assert "eva.pos_embed" in summary["loaded"]
    assert loaded.eva.pos_embed.shape[1] == 2 * 6 * 4
