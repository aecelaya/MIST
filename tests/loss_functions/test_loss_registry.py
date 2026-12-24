"""Unit tests for the loss function registry in MIST."""

import pytest
from torch import nn

# MIST imports.
from mist.loss_functions import loss_registry
from mist.loss_functions.base import SegmentationLoss


class DummyLoss(SegmentationLoss):
    """A dummy loss function for testing the registry."""

    def forward(self, y_true, y_pred, *args, **kwargs):
        return y_pred.sum()


def test_register_and_get_loss():
    """Test registering and retrieving a loss function."""
    name = "dummy_loss"
    # Register
    decorator = loss_registry.register_loss(name)
    decorated_class = decorator(DummyLoss)
    assert decorated_class is DummyLoss

    # Retrieve
    retrieved = loss_registry.get_loss(name)
    assert retrieved is DummyLoss

    # Instantiate and check behavior
    loss_instance = retrieved()
    assert isinstance(loss_instance, nn.Module)
    assert isinstance(loss_instance, SegmentationLoss)


def test_register_duplicate_loss_raises():
    """Test that registering the same loss name twice raises an error."""
    name = "duplicate_loss"
    loss_registry.register_loss(name)(DummyLoss)
    with pytest.raises(ValueError, match=f"Loss '{name}' is already registered."):
        loss_registry.register_loss(name)(DummyLoss)


def test_get_unregistered_loss_raises():
    """Test that requesting an unknown loss raises ValueError."""
    with pytest.raises(ValueError, match="Loss 'not_found' is not registered"):
        loss_registry.get_loss("not_found")


def test_list_registered_losses_contains_expected():
    """Test that listing registered losses works."""
    name = "another_dummy"
    loss_registry.register_loss(name)(DummyLoss)
    registered = loss_registry.list_registered_losses()
    assert name in registered


class _ParentLoss(SegmentationLoss):
    def __init__(self, smooth: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.smooth = smooth

    def forward(self, y_true, y_pred, **kwargs):
        return y_pred.sum()


class _ChildLoss(_ParentLoss):
    def __init__(self, tau_mm: float = 2.0, *, power: float = 1.0, **kwargs):
        super().__init__(**kwargs)


def test_loss_param_names_walks_the_class_hierarchy():
    """Parameters of every __init__ up the hierarchy are accepted."""
    names = loss_registry.loss_param_names(_ChildLoss)
    assert {"tau_mm", "power", "smooth", "exclude_background"} <= names
    assert "kwargs" not in names and "self" not in names


def test_loss_param_names_accepts_plain_callables():
    def build(alpha=0.5, **kwargs):
        return None

    assert loss_registry.loss_param_names(build) == frozenset({"alpha"})


def test_check_loss_params_accepts_known_params():
    loss_registry.check_loss_params("child", _ChildLoss, {"tau_mm": 3.0, "smooth": 0.5})


def test_check_loss_params_rejects_unknown_with_suggestion():
    with pytest.raises(ValueError, match=r"'tau_m' \(did you mean 'tau_mm'\?\)"):
        loss_registry.check_loss_params("child", _ChildLoss, {"tau_m": 3.0})


def test_check_loss_params_rejects_reserved_names():
    with pytest.raises(ValueError, match="MIST sets it from the config"):
        loss_registry.check_loss_params("child", _ChildLoss, {"tau_mm": 1.0}, reserved={"tau_mm"})


def test_check_loss_params_rejects_non_mapping():
    with pytest.raises(ValueError, match="must be an object"):
        loss_registry.check_loss_params("child", _ChildLoss, ["tau_mm"])


def test_real_losses_accept_their_documented_params():
    """The parameters the docs name for built-in losses are accepted."""
    import mist.loss_functions  # noqa: F401  (registers the losses)

    loss_registry.check_loss_params(
        "volumetric_sddl",
        loss_registry.get_loss("volumetric_sddl"),
        {"tau_mm": 2.0, "tau_safety_factor": 1.5, "boundary_ksize": 3},
        reserved={"sddl_spacing_xyz"},
    )
    loss_registry.check_loss_params(
        "vessel_sddl", loss_registry.get_loss("vessel_sddl"), {"cldice_alpha": 0.3, "iterations": 5}
    )
    loss_registry.check_loss_params(
        "gsl", loss_registry.get_loss("gsl"), {"exclude_background": True}
    )
