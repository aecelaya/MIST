"""exclude_background changes only the Dice term, for every registered loss.

CE always includes the background, and the boundary, distance, surface and
clDice terms always leave it out, so turning the flag on must change each loss
by exactly the change in its Dice term, scaled by that term's weight.
"""

import pytest
import torch
import torch.nn.functional as F

# MIST imports.
from mist.analyze_data.analyzer_utils import build_base_config
from mist.loss_functions.loss_registry import check_loss_params, get_loss
from mist.loss_functions.losses.dice import DiceLoss

# Losses that need the voxel spacing, which MIST sets from the config.
SPACING_KWARGS = {"sddl_spacing_xyz": (1.0, 1.0, 1.0)}
ALL_LOSSES = ["dice", "dice_ce", "bl", "hdos", "dwce", "cldice", "volumetric_sddl", "vessel_sddl"]
COMPOSITE_LOSSES = ["bl", "hdos", "dwce", "cldice", "volumetric_sddl", "vessel_sddl"]


@pytest.fixture(name="inputs")
def fixture_inputs():
    """Labels, logits and a distance map for a batch of two, three classes."""
    gen = torch.Generator().manual_seed(0)
    y = torch.randint(0, 3, (2, 1, 12, 12, 12), generator=gen)
    x = 2 * torch.randn(2, 3, 12, 12, 12, generator=gen)
    dtm = torch.randn(2, 3, 12, 12, 12, generator=gen)
    return y, x, dtm


def _build(name, exclude_background):
    kwargs = SPACING_KWARGS if "sddl" in name else {}
    return get_loss(name)(exclude_background=exclude_background, **kwargs)


def _dice_change(y, x):
    """Change in soft Dice when the background is left out."""
    return float(DiceLoss(exclude_background=True)(y, x) - DiceLoss()(y, x))


@pytest.mark.parametrize("name", ALL_LOSSES)
def test_config_accepts_exclude_background(name):
    """training.loss.params may set exclude_background for every loss."""
    check_loss_params(name, get_loss(name), {"exclude_background": True})


def test_new_analyzed_config_uses_foreground_dice_ce(inputs):
    """The generated training loss computes foreground Dice plus all-class CE."""
    y, x, _ = inputs
    config = build_base_config()["training"]["loss"]
    loss = get_loss(config["name"])(**config["params"])
    expected = 0.5 * (DiceLoss(exclude_background=True)(y, x) + F.cross_entropy(x, y[:, 0]))
    torch.testing.assert_close(loss(y, x), expected)


@pytest.mark.parametrize(
    "config",
    [
        {"name": "dice_ce"},
        {"name": "dice_ce", "params": {}},
        {"name": "dice_ce", "params": {"exclude_background": False}},
    ],
)
def test_legacy_or_explicit_config_keeps_background_dice(config, inputs):
    """Old configs and an explicit false still compute Dice over every class."""
    y, x, _ = inputs
    loss = get_loss(config["name"])(**config.get("params", {}))
    expected = 0.5 * (DiceLoss()(y, x) + F.cross_entropy(x, y[:, 0]))
    torch.testing.assert_close(loss(y, x), expected)


@pytest.mark.parametrize("name", ["dice", "dice_ce"])
def test_region_losses_change_only_dice(name, inputs):
    """Dice changes by the Dice change; Dice+CE by half of it (CE unchanged)."""
    y, x, _ = inputs
    change = float(_build(name, True)(y, x) - _build(name, False)(y, x))
    expected = _dice_change(y, x) * (1.0 if name == "dice" else 0.5)
    assert change == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("name", COMPOSITE_LOSSES)
@pytest.mark.parametrize("alpha", [1.0, 0.5, 0.0])
def test_composite_losses_change_only_dice(name, alpha, inputs):
    """The extra term is unchanged; only the region term's Dice moves."""
    y, x, dtm = inputs
    loss_bg, loss_no_bg = _build(name, False), _build(name, True)
    change = float(loss_no_bg(y, x, dtm=dtm, alpha=alpha) - loss_bg(y, x, dtm=dtm, alpha=alpha))
    # vessel_sddl's region term is itself cldice_alpha * Dice+CE + (1 - cldice_alpha) * clDice.
    region_weight = alpha * (loss_bg.cldice_alpha if name == "vessel_sddl" else 1.0)
    expected = region_weight * 0.5 * _dice_change(y, x)
    assert change == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("name", ["dice_ce"] + COMPOSITE_LOSSES)
def test_ce_gradient_unchanged(name, inputs):
    """With the flag on, the gradient differs from the default only by the Dice gradient."""
    y, x, dtm = inputs

    def grad(loss, dice_weight):
        z = x.clone().requires_grad_(True)
        total = loss(y, z, dtm=dtm, alpha=0.5) - dice_weight * DiceLoss(
            exclude_background=loss.exclude_background
        )(y, z)
        (g,) = torch.autograd.grad(total, z)
        return g

    region_weight = 0.5 * (_build(name, False).cldice_alpha if name == "vessel_sddl" else 1.0)
    dice_weight = 0.5 * (1.0 if name == "dice_ce" else region_weight)
    torch.testing.assert_close(
        grad(_build(name, True), dice_weight),
        grad(_build(name, False), dice_weight),
        atol=1e-6,
        rtol=1e-4,
    )


@pytest.mark.parametrize("name", ["dice_ce"] + COMPOSITE_LOSSES)
def test_ce_keeps_background_when_excluded(name, inputs):
    """With the flag on, CE is still scored over all classes, background included.

    At alpha = 1 the composite losses reduce to their region term, which must
    equal 0.5 * (foreground Dice + CE over all C classes). The same sum with
    background voxels ignored in CE must not match, so the check can tell the
    two apart.
    """
    y, x, dtm = inputs
    loss = _build(name, True)
    value = loss(y, x, dtm=dtm, alpha=1.0) if name != "dice_ce" else loss(y, x)
    if name == "vessel_sddl":
        # Region term is cldice_alpha * Dice+CE + (1 - cldice_alpha) * clDice;
        # take Dice+CE alone through the parent CLDice at its own alpha = 1.
        value = super(type(loss), loss).forward(y, x, alpha=1.0)

    dice_fg = DiceLoss(exclude_background=True)(y, x)
    ce_all = F.cross_entropy(x, y[:, 0])
    ce_no_bg = F.cross_entropy(x, y[:, 0], ignore_index=0)
    assert float(value) == pytest.approx(float(0.5 * (dice_fg + ce_all)), abs=1e-5)
    assert float(value) != pytest.approx(float(0.5 * (dice_fg + ce_no_bg)), abs=1e-3)
