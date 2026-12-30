"""Tests for the SDDL losses: SurfaceBandLogic, VolumetricSDDL, VesselSDDL."""

import warnings
from unittest import mock

import pytest
import torch
from torch.nn import functional as F

from mist.loss_functions.loss_registry import get_loss
from mist.loss_functions.losses.cl_dice import CLDice
from mist.loss_functions.losses.dice_cross_entropy import DiceCELoss
from mist.loss_functions.losses.surface_dice_dilation import (
    SurfaceBandLogic,
    VesselSDDL,
    VolumetricSDDL,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

ISOTROPIC = (1.0, 1.0, 1.0)
ANISOTROPIC = (1.0, 1.0, 3.0)  # coarser z-axis


def _make_mock_data(
    n_classes: int = 3,
    batch_size: int = 2,
    size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random raw inputs: label ints (B, 1, X, Y, Z) and logits (B, C, X, Y, Z)."""
    y_true = torch.randint(0, n_classes, size=(batch_size, 1, size, size, size))
    y_pred = torch.randn((batch_size, n_classes, size, size, size))
    return y_true, y_pred


def _make_logic(spacing=ISOTROPIC, tau_mm="auto", far_weight=1.0) -> SurfaceBandLogic:
    return SurfaceBandLogic(
        spacing_xyz=spacing,
        tau_mm=tau_mm,
        tau_safety_factor=1.25,
        far_weight=far_weight,
        eps=1e-6,
    )


def _sphere(center, radius, size=16) -> torch.Tensor:
    grid = torch.stack(torch.meshgrid(*[torch.arange(size)] * 3, indexing="ij"), 0).float()
    c = torch.tensor(center, dtype=torch.float32).view(3, 1, 1, 1)
    return (((grid - c) ** 2).sum(0) <= radius**2).float()


def _logits_from_mask(mask: torch.Tensor, conf: float = 4.0) -> torch.Tensor:
    """Two-class logits (1, 2, X, Y, Z) whose argmax is ``mask``."""
    fg = (2 * mask - 1) * conf
    return torch.stack([torch.zeros_like(fg), fg], 0)[None]


def _fg_margin_grad(loss_fn, y_true, logits) -> torch.Tensor:
    """d loss / d (fg logit - bg logit) for a two-class problem."""
    x = logits.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(loss_fn(y_true, x), x)
    return g[0, 1] - g[0, 0]


# ---------------------------------------------------------------------------
# SurfaceBandLogic: construction
# ---------------------------------------------------------------------------


class TestSurfaceBandLogicInit:
    """Tolerance resolution and argument checks."""

    def test_auto_tau_equals_max_spacing_times_safety_factor(self):
        assert _make_logic(ANISOTROPIC).tau_mm == pytest.approx(3.0 * 1.25)

    def test_auto_tau_case_insensitive(self):
        assert _make_logic(ISOTROPIC, tau_mm="AUTO").tau_mm == pytest.approx(1.25)

    def test_explicit_tau_stored(self):
        assert _make_logic(ISOTROPIC, tau_mm=2.0).tau_mm == 2.0

    def test_explicit_tau_below_max_spacing_warns(self):
        with pytest.warns(UserWarning, match="tau_mm"):
            _make_logic(ANISOTROPIC, tau_mm=1.5)

    def test_explicit_tau_at_or_above_max_spacing_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _make_logic(ANISOTROPIC, tau_mm=3.0)

    def test_invalid_spacing_length_raises(self):
        with pytest.raises(ValueError, match="3-tuple"):
            _make_logic((1.0, 1.0))

    def test_non_positive_spacing_raises(self):
        with pytest.raises(ValueError, match="positive"):
            _make_logic((1.0, 0.0, 1.0))

    def test_negative_far_weight_raises(self):
        with pytest.raises(ValueError, match="far_weight"):
            _make_logic(far_weight=-0.1)

    def test_non_positive_tau_raises(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="tau_mm must be positive"):
                _make_logic(tau_mm=0.0)

    def test_kernel_is_not_saved_in_state_dict(self):
        assert "band_kernel" not in _make_logic().state_dict()


# ---------------------------------------------------------------------------
# SurfaceBandLogic: tolerance band
# ---------------------------------------------------------------------------


class TestToleranceBand:
    """The band is an ellipsoidal dilation, in mm, of the target surface."""

    def test_isotropic_kernel_is_a_ball(self):
        """tau 1.25 at 1 mm keeps the centre and its 6 face neighbours only."""
        kernel = _make_logic(ISOTROPIC).band_kernel
        assert kernel.shape == (1, 1, 3, 3, 3)
        assert kernel.sum() == 7

    def test_kernel_excludes_box_corners(self):
        kernel = _make_logic(ISOTROPIC, tau_mm=3.0).band_kernel[0, 0]
        assert kernel.shape == (7, 7, 7)
        assert kernel[3, 3, 3] == 1 and kernel[6, 3, 3] == 1
        assert kernel[6, 6, 6] == 0

    def test_anisotropic_kernel_radius_follows_spacing(self):
        """At (1, 1, 3) mm and tau 2 mm the ball has no extent along z."""
        with pytest.warns(UserWarning, match="no extent along the coarse axis"):
            kernel = _make_logic(ANISOTROPIC, tau_mm=2.0).band_kernel
        assert kernel.shape == (1, 1, 5, 5, 1)
        assert kernel.sum() == 13  # offsets with i^2 + j^2 <= 4

    @pytest.mark.parametrize(
        ("axis", "expected"),
        [(2, range(4, 12)), (4, range(6, 10))],  # x: 3 voxels each way; z: 1
    )
    def test_band_extent_in_mm_per_axis(self, axis, expected):
        """A flat interface between index 7 and 8 gets a band tau mm wide.

        Spacing (1, 1, 3) with tau 3.75 mm reaches 3 voxels along x and 1
        along z, beyond the two surface voxels.
        """
        y = torch.zeros(1, 1, 16, 16, 16)
        y.narrow(axis, 0, 8).fill_(1.0)
        band = _make_logic(ANISOTROPIC).tolerance_band(y)
        line = band[0, 0].movedim(axis - 2, 0)[:, 8, 8]
        assert line.nonzero().flatten().tolist() == list(expected)

    def test_patch_edges_are_not_surfaces(self):
        y = torch.ones(1, 1, 8, 8, 8)
        assert _make_logic().tolerance_band(y).sum() == 0


# ---------------------------------------------------------------------------
# SurfaceBandLogic: loss values and gradients
# ---------------------------------------------------------------------------


class TestSurfaceBandLogicForward:
    """Loss values, masking and gradient behaviour."""

    def test_returns_finite_non_negative_scalar(self):
        y_true, y_pred = _make_mock_data()
        loss = _make_logic()(y_true, y_pred)
        assert loss.ndim == 0 and torch.isfinite(loss) and loss >= 0

    def test_confident_perfect_prediction_gives_near_zero_loss(self):
        mask = _sphere((8, 8, 8), 4)
        loss = _make_logic()(mask[None, None], _logits_from_mask(mask, conf=12.0))
        assert loss < 1e-3

    def test_binary_shifted_sphere_gradients_are_corrective(self):
        """The binary shifted-sphere example has corrective error gradients."""
        target = _sphere((8, 8, 8), 4)
        pred = _sphere((10, 8, 8), 4)
        g = _fg_margin_grad(_make_logic(), target[None, None], _logits_from_mask(pred))
        missed, extra = target.bool() & ~pred.bool(), pred.bool() & ~target.bool()
        assert (g[missed] <= 0).all()  # descent raises the fg margin
        assert (g[extra] >= 0).all()  # descent lowers it
        assert (g[missed] < 0).any() and (g[extra] > 0).any()

    def test_gradient_does_not_vanish_for_confident_far_errors(self):
        """A confidently wrong voxel far from the target keeps its gradient."""
        target = _sphere((8, 8, 8), 3)
        grads = []
        for logit in (4.6, 6.9, 18.0, 30.0, 60.0):
            x = _logits_from_mask(target, conf=8.0)
            x[0, 1, 0, 0, 0] = logit
            grads.append(_fg_margin_grad(_make_logic(), target[None, None], x)[0, 0, 0])
        assert grads[0] > 0 and grads[1] > 0
        assert grads[1] / grads[0] > 0.9
        assert all(g > 0.9 * grads[0] for g in grads[2:])

    @pytest.mark.parametrize("n_classes", [2, 3])
    def test_matches_probability_reference_at_moderate_logits(self, n_classes):
        """Stable evaluation preserves the mathematical loss and full gradient."""
        torch.manual_seed(31)
        target = _sphere((8, 8, 8), 3)[None, None].long()
        logits = torch.randn(1, n_classes, 16, 16, 16, requires_grad=True)
        reference_logits = logits.detach().clone().requires_grad_()
        logic = _make_logic()
        actual = logic(target, logits)

        y = F.one_hot(target[:, 0], n_classes).movedim(-1, 1).float()[:, 1:]
        p = reference_logits.softmax(dim=1)[:, 1:]
        band = logic.tolerance_band(y)
        far = 1 - band
        dims = (2, 3, 4)
        valid = (band.sum(dim=dims) > 0).float()
        dice = 1 - 2 * (band * p * y).sum(dim=dims) / (
            (band * p).sum(dim=dims) + (band * y).sum(dim=dims) + logic.eps)
        band_loss = (dice * valid).sum() / valid.sum().clamp_min(1)
        bce = F.binary_cross_entropy(p, y, reduction="none")
        far_loss = (far * bce).sum(dim=dims) / far.sum(dim=dims).clamp_min(1)
        expected = band_loss + logic.far_weight * far_loss.mean()
        actual_grad = torch.autograd.grad(actual, logits)[0]
        expected_grad = torch.autograd.grad(expected, reference_logits)[0]
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-4, atol=2e-8)

    @pytest.mark.parametrize("n_classes", [2, 3])
    @pytest.mark.parametrize("target_class", [0, 1])
    @pytest.mark.parametrize("error_margin", [18.0, 30.0, 60.0])
    def test_extreme_far_errors_match_analytical_gradients(
        self, n_classes, target_class, error_margin
    ):
        """Uniform targets have no band, so exact BCE gradients are known."""
        size = 4
        target = torch.full((1, 1, size, size, size), target_class)
        point_logits = torch.zeros(n_classes, dtype=torch.float64)
        point_logits[1] = error_margin if target_class == 0 else -error_margin
        logits = point_logits.float()[None, :, None, None, None].expand(
            1, n_classes, size, size, size
        ).clone().requires_grad_()
        loss = _make_logic()(target, logits)
        grad = torch.autograd.grad(loss, logits)[0]
        assert torch.isfinite(loss) and torch.isfinite(grad).all()

        expected = torch.zeros(n_classes, dtype=torch.float64)
        for c in range(1, n_classes):
            others = [k for k in range(n_classes) if k != c]
            rest = point_logits[others]
            margin = point_logits[c] - torch.logsumexp(rest, dim=0)
            delta = torch.sigmoid(margin) - float(target_class == c)
            expected[c] += delta
            expected[others] -= delta * rest.softmax(dim=0)
        expected /= (n_classes - 1) * size**3
        torch.testing.assert_close(grad[0, :, 0, 0, 0].double(), expected, rtol=2e-5, atol=2e-9)
        direction = grad[0, 1, 0, 0, 0] - grad[0, 0, 0, 0, 0]
        assert direction * (1 if target_class == 0 else -1) > 1e-3

    def test_false_positives_in_an_absent_class_are_penalized(self):
        y_true = torch.zeros(1, 1, 8, 8, 8)
        x = torch.zeros(1, 2, 8, 8, 8)
        x[0, 1] = -8.0
        clean = _make_logic()(y_true, x)
        x[0, 1, 2:4, 2:4, 2:4] = 4.0
        assert _make_logic()(y_true, x) > clean + 1e-3

    def test_pairs_without_a_target_surface_are_left_out_of_band_dice(self):
        """With far_weight 0, an absent class adds nothing to the mean."""
        logic = _make_logic(far_weight=0.0)
        mask = _sphere((8, 8, 8), 4)
        y_true = torch.stack([mask, torch.zeros_like(mask)])[:, None]
        x = torch.cat([_logits_from_mask(_sphere((9, 8, 8), 4))] * 2)
        assert torch.isclose(logic(y_true, x), logic(y_true[:1], x[:1]))

    def test_all_empty_targets_give_zero_band_loss_with_graph(self):
        x = torch.randn(2, 2, 8, 8, 8, requires_grad=True)
        loss = _make_logic(far_weight=0.0)(torch.zeros(2, 1, 8, 8, 8), x)
        assert loss.item() == 0.0
        loss.backward()

    def test_far_weight_scales_the_far_term_linearly(self):
        y_true, y_pred = _make_mock_data(size=12)
        l0, l1, l2 = (_make_logic(far_weight=w)(y_true, y_pred) for w in (0.0, 1.0, 2.0))
        assert torch.isclose(l2 - l0, 2 * (l1 - l0), atol=1e-6)

    def test_runs_under_autocast(self):
        y_true, y_pred = _make_mock_data()
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            loss = _make_logic(ANISOTROPIC)(y_true, y_pred)
        assert loss.dtype == torch.float32 and torch.isfinite(loss)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# VolumetricSDDL
# ---------------------------------------------------------------------------


class TestVolumetricSDDL:
    """Tests for VolumetricSDDL (Dice+CE + surface term)."""

    def test_forward_returns_scalar(self):
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC)
        y_true, y_pred = _make_mock_data()
        loss = loss_fn(y_true, y_pred)
        assert loss.ndim == 0

    def test_loss_is_finite(self):
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred))

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
    def test_alpha_stability(self, alpha):
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred, alpha=alpha))

    def test_alpha_one_returns_dice_ce(self):
        """alpha=1.0 must return pure DiceCE without calling surface logic."""
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC)
        y_true, y_pred = _make_mock_data()

        with mock.patch.object(
            loss_fn.surface_logic, "forward", wraps=loss_fn.surface_logic.forward
        ) as mock_surf:
            loss = loss_fn(y_true, y_pred, alpha=1.0)
            mock_surf.assert_not_called()

        # Value must match DiceCELoss on the same inputs.
        expected = DiceCELoss()(y_true, y_pred)
        assert torch.isclose(loss, expected, atol=1e-5)

    def test_alpha_zero_uses_only_surface_term(self):
        """alpha=0.0 must call the surface logic and return only that term."""
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC)
        y_true, y_pred = _make_mock_data()

        with mock.patch.object(
            loss_fn.surface_logic, "forward", wraps=loss_fn.surface_logic.forward
        ) as mock_surf:
            loss_fn(y_true, y_pred, alpha=0.0)
            mock_surf.assert_called_once()

    def test_changing_alpha_changes_loss(self):
        """Different alpha values must produce different loss values."""
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC)
        y_true, y_pred = _make_mock_data()
        loss_a = loss_fn(y_true, y_pred, alpha=0.0)
        loss_b = loss_fn(y_true, y_pred, alpha=1.0)
        assert not torch.isclose(loss_a, loss_b)

    def test_exclude_background(self):
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC, exclude_background=True)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred))

    def test_anisotropic_spacing(self):
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ANISOTROPIC)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred))

    @pytest.mark.parametrize("is_false_negative", [False, True])
    def test_region_ce_corrects_saturated_errors_inside_band(self, is_false_negative):
        """Band Dice saturation is separate from the far-field numerical fix."""
        target = _sphere((8, 8, 8), 4)
        position = (11, 8, 8) if is_false_negative else (13, 8, 8)
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC, exclude_background=True)
        band = loss_fn.surface_logic.tolerance_band(target[None, None])
        assert band[(0, 0, *position)] == 1
        logits = _logits_from_mask(target, conf=8)
        logits[(0, 1, *position)] = -30 if is_false_negative else 30
        sign = -1 if is_false_negative else 1
        surface = _fg_margin_grad(loss_fn.surface_logic, target[None, None], logits)[position]
        composite = _fg_margin_grad(loss_fn, target[None, None], logits)[position]
        assert surface.abs() < 1e-10
        assert sign * composite > 1e-5

    def test_explicit_tau_mm(self):
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC, tau_mm=2.0)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred))

    def test_invalid_spacing_raises(self):
        with pytest.raises(ValueError, match="3-tuple"):
            VolumetricSDDL(sddl_spacing_xyz=(1.0, 1.0))  # 2-tuple, not 3

    def test_tau_below_max_spacing_warns(self):
        with pytest.warns(UserWarning, match="tau_mm"):
            VolumetricSDDL(sddl_spacing_xyz=ANISOTROPIC, tau_mm=0.5)

    def test_registered_in_loss_registry(self):
        assert get_loss("volumetric_sddl") is VolumetricSDDL

    def test_surface_logic_is_submodule(self):
        """surface_logic must be an nn.Module so its parameters are tracked."""
        loss_fn = VolumetricSDDL(sddl_spacing_xyz=ISOTROPIC)
        assert isinstance(loss_fn.surface_logic, torch.nn.Module)


# ---------------------------------------------------------------------------
# VesselSDDL
# ---------------------------------------------------------------------------


class TestVesselSDDL:
    """Tests for VesselSDDL (CLDice + surface term)."""

    def test_forward_returns_scalar(self):
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, iterations=2)
        y_true, y_pred = _make_mock_data()
        loss = loss_fn(y_true, y_pred)
        assert loss.ndim == 0

    def test_loss_is_finite(self):
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, iterations=2)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred))

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
    def test_alpha_stability(self, alpha):
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, iterations=2)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred, alpha=alpha))

    def test_alpha_one_returns_cldice(self):
        """alpha=1.0 must return pure CLDice without calling surface logic."""
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, iterations=2)
        y_true, y_pred = _make_mock_data()

        with mock.patch.object(
            loss_fn.surface_logic, "forward", wraps=loss_fn.surface_logic.forward
        ) as mock_surf:
            loss = loss_fn(y_true, y_pred, alpha=1.0)
            mock_surf.assert_not_called()

        # Value must match CLDice at its fixed inner weighting (cldice_alpha).
        reference = CLDice(iterations=2)(y_true, y_pred, alpha=0.5)
        assert torch.isclose(loss, reference, atol=1e-5)

    @pytest.mark.parametrize("alpha", [0.0, 0.3, 0.7, 1.0])
    def test_scheduled_alpha_not_applied_twice(self, alpha):
        """Scheduled alpha weights only CLDice vs. surface; CLDice keeps cldice_alpha."""
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, iterations=2, cldice_alpha=0.25)
        y_true, y_pred = _make_mock_data()

        cl = CLDice(iterations=2)(y_true, y_pred, alpha=0.25)
        surf = loss_fn.surface_logic(y_true, y_pred)
        expected = alpha * cl + (1.0 - alpha) * surf

        assert torch.isclose(loss_fn(y_true, y_pred, alpha=alpha), expected, atol=1e-5)

    def test_alpha_zero_uses_only_surface_term(self):
        """alpha=0.0 must call the surface logic and return only that term."""
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, iterations=2)
        y_true, y_pred = _make_mock_data()

        with mock.patch.object(
            loss_fn.surface_logic, "forward", wraps=loss_fn.surface_logic.forward
        ) as mock_surf:
            loss_fn(y_true, y_pred, alpha=0.0)
            mock_surf.assert_called_once()

    def test_changing_alpha_changes_loss(self):
        """Different alpha values must produce different loss values."""
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, iterations=2)
        y_true, y_pred = _make_mock_data()
        loss_a = loss_fn(y_true, y_pred, alpha=0.0)
        loss_b = loss_fn(y_true, y_pred, alpha=1.0)
        assert not torch.isclose(loss_a, loss_b)

    def test_exclude_background(self):
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC, exclude_background=True, iterations=2)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred))

    def test_anisotropic_spacing(self):
        loss_fn = VesselSDDL(sddl_spacing_xyz=ANISOTROPIC, iterations=2)
        y_true, y_pred = _make_mock_data()
        assert torch.isfinite(loss_fn(y_true, y_pred))

    def test_invalid_spacing_raises(self):
        with pytest.raises(ValueError, match="3-tuple"):
            VesselSDDL(sddl_spacing_xyz=(1.0, 1.0))

    def test_tau_below_max_spacing_warns(self):
        with pytest.warns(UserWarning, match="tau_mm"):
            VesselSDDL(sddl_spacing_xyz=ANISOTROPIC, tau_mm=0.5)

    def test_registered_in_loss_registry(self):
        assert get_loss("vessel_sddl") is VesselSDDL

    def test_surface_logic_is_submodule(self):
        """surface_logic must be an nn.Module so its parameters are tracked."""
        loss_fn = VesselSDDL(sddl_spacing_xyz=ISOTROPIC)
        assert isinstance(loss_fn.surface_logic, torch.nn.Module)
