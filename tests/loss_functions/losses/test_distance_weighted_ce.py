"""Unit tests for the distance-weighted cross-entropy (DWCE) loss."""

import pytest
import torch
import torch.nn.functional as F

from mist.loss_functions.loss_registry import get_loss
from mist.loss_functions.losses.dice_cross_entropy import DiceCELoss
from mist.loss_functions.losses.distance_weighted_ce import DistanceWeightedCELoss


def _make_mock_data(
    n_classes: int = 3,
    batch_size: int = 2,
    size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random labels (B, 1, ...), logits (B, C, ...), and signed DTMs (B, C, ...)."""
    y_true = torch.randint(0, n_classes, size=(batch_size, 1, size, size, size))
    y_pred = torch.randn((batch_size, n_classes, size, size, size))
    dtm = torch.empty((batch_size, n_classes, size, size, size)).uniform_(-1.0, 1.0)
    return y_true, y_pred, dtm


def _expected_distance_term(y_true, y_pred, dtm, power, eps):
    """Reference computation of the distance-weighted term (foreground only)."""
    n_classes = y_pred.shape[1]
    y_oh = F.one_hot(y_true.squeeze(1), num_classes=n_classes).permute(0, 4, 1, 2, 3)[:, 1:]
    p = torch.softmax(y_pred.double(), dim=1)[:, 1:]
    w = dtm[:, 1:].double().abs() ** power
    bce = -(y_oh * torch.log(p) + (1 - y_oh) * torch.log(1 - p))
    dims = (2, 3, 4)
    return ((w * bce).sum(dims) / (w.sum(dims) + eps)).mean()


class TestDistanceWeightedCELoss:
    """Tests for DistanceWeightedCELoss."""

    def test_default_init(self):
        loss_fn = DistanceWeightedCELoss()
        assert loss_fn.exclude_background is False
        assert loss_fn.power == 1.0

    def test_registered_in_loss_registry(self):
        assert get_loss("dwce") is DistanceWeightedCELoss

    def test_removed_gsl_points_to_dwce(self):
        with pytest.raises(ValueError, match="use 'dwce'"):
            get_loss("gsl")

    @pytest.mark.parametrize("power", [0.0, -1.0])
    def test_non_positive_power_raises(self, power):
        with pytest.raises(ValueError, match="power must be positive"):
            DistanceWeightedCELoss(power=power)

    def test_forward_returns_finite_scalar(self):
        loss_fn = DistanceWeightedCELoss()
        y_true, y_pred, dtm = _make_mock_data()
        loss = loss_fn(y_true, y_pred, dtm=dtm)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_missing_dtm_raises_error(self):
        loss_fn = DistanceWeightedCELoss()
        y_true, y_pred, _ = _make_mock_data()
        with pytest.raises(ValueError, match="requires 'dtm'"):
            loss_fn(y_true, y_pred)

    @pytest.mark.parametrize("exclude_background", [False, True])
    @pytest.mark.parametrize("power", [1.0, 2.0])
    def test_distance_term_matches_reference(self, exclude_background, power):
        """alpha=0 isolates the distance term; background is always excluded from it."""
        loss_fn = DistanceWeightedCELoss(exclude_background=exclude_background, power=power)
        y_true, y_pred, dtm = _make_mock_data(n_classes=3)

        loss = loss_fn(y_true, y_pred, dtm=dtm, alpha=0.0)
        expected = _expected_distance_term(
            y_true, y_pred, dtm, power, loss_fn.avoid_division_by_zero
        )
        assert torch.isclose(loss.double(), expected, atol=1e-5)

    def test_alpha_one_returns_dice_ce(self):
        loss_fn = DistanceWeightedCELoss()
        y_true, y_pred, dtm = _make_mock_data()
        loss = loss_fn(y_true, y_pred, dtm=dtm, alpha=1.0)
        assert torch.isclose(loss, DiceCELoss()(y_true, y_pred), atol=1e-6)

    def test_alpha_blends_terms(self):
        loss_fn = DistanceWeightedCELoss()
        y_true, y_pred, dtm = _make_mock_data()
        region = loss_fn(y_true, y_pred, dtm=dtm, alpha=1.0)
        distance = loss_fn(y_true, y_pred, dtm=dtm, alpha=0.0)
        mixed = loss_fn(y_true, y_pred, dtm=dtm, alpha=0.3)
        assert torch.isclose(mixed, 0.3 * region + 0.7 * distance, atol=1e-5)

    def test_absent_class_reduces_to_mean_bce(self):
        """A normalized DTM of all ones (absent class) gives the plain mean BCE."""
        loss_fn = DistanceWeightedCELoss()
        y_true = torch.zeros(1, 1, 6, 6, 6, dtype=torch.long)  # only background
        y_pred = torch.randn(1, 2, 6, 6, 6)
        dtm = torch.ones(1, 2, 6, 6, 6)

        loss = loss_fn(y_true, y_pred, dtm=dtm, alpha=0.0)
        p_fg = torch.softmax(y_pred, dim=1)[:, 1]
        expected = -torch.log(1 - p_fg).mean()
        assert torch.isclose(loss, expected, atol=1e-5)

    @pytest.mark.parametrize("p_fg", [0.9, 0.99, 0.999])
    def test_confident_errors_keep_their_gradient(self, p_fg):
        """A confidently wrong voxel gets about weight * (p - y), not a vanishing gradient."""
        loss_fn = DistanceWeightedCELoss()
        y_true = torch.zeros(1, 1, 4, 4, 4, dtype=torch.long)
        logits = torch.zeros(1, 2, 4, 4, 4)
        logits[0, 0] = 8.0  # everything confidently background ...
        logits[0, 1, 0, 0, 0] = 8.0 + float(torch.logit(torch.tensor(p_fg)))  # ... except one voxel
        logits.requires_grad_(True)
        dtm = torch.ones(1, 2, 4, 4, 4)

        loss = loss_fn(y_true, logits, dtm=dtm, alpha=0.0)
        (grad,) = torch.autograd.grad(loss, logits)

        n_voxels = 4**3
        expected = p_fg / n_voxels  # weight / sum(weights) * (p - y)
        assert grad[0, 1, 0, 0, 0].item() == pytest.approx(expected, rel=0.05)

    def test_extreme_logits_stay_finite(self):
        """Logit-based BCE keeps extreme-logit losses and gradients finite."""
        loss_fn = DistanceWeightedCELoss()
        y_true, _, dtm = _make_mock_data(n_classes=3)
        y_pred = (torch.randn(2, 3, 8, 8, 8) * 60.0).requires_grad_(True)

        loss = loss_fn(y_true, y_pred, dtm=dtm, alpha=0.0)
        (grad,) = torch.autograd.grad(loss, y_pred)
        assert torch.isfinite(loss)
        assert torch.all(torch.isfinite(grad))

    def test_bfloat16_logits(self):
        """The distance term is computed in float32 under mixed precision."""
        loss_fn = DistanceWeightedCELoss()
        y_true, y_pred, dtm = _make_mock_data()
        loss = loss_fn(y_true, y_pred.bfloat16(), dtm=dtm.bfloat16(), alpha=0.0)
        assert torch.isfinite(loss)

    @pytest.mark.parametrize("margin", [18.0, 30.0, 100.0])
    @pytest.mark.parametrize("target", [0, 1])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_saturated_binary_errors_keep_gradient(self, margin, target, dtype):
        """Confident false positives and negatives retain the weighted CE residual."""
        signed_margin = margin if target == 0 else -margin
        logits = torch.tensor([0.0, signed_margin], dtype=dtype)
        logits = logits.reshape(1, 2, 1, 1, 1).requires_grad_()
        labels = torch.full((1, 1, 1, 1, 1), target, dtype=torch.long)
        loss_fn = DistanceWeightedCELoss()
        loss = loss_fn(labels, logits, dtm=torch.ones_like(logits), alpha=0.0)
        gradient = torch.autograd.grad(loss, logits)[0].flatten()
        scale = 1.0 / (1.0 + loss_fn.avoid_division_by_zero)
        assert loss.item() == pytest.approx(margin * scale, rel=2e-6)
        assert gradient[1].item() == pytest.approx((1.0 if target == 0 else -1.0) * scale, rel=2e-6)
        assert gradient[0].item() == pytest.approx(-gradient[1].item(), rel=2e-6)

    def test_saturated_multiclass_false_positive_corrects_all_logits(self):
        """A saturated foreground class still competes against all other classes."""
        logits = torch.tensor([0.0, 100.0, -2.0]).reshape(1, 3, 1, 1, 1)
        logits.requires_grad_()
        labels = torch.zeros(1, 1, 1, 1, 1, dtype=torch.long)
        dtm = torch.zeros_like(logits)
        dtm[:, 1] = 1.0  # Isolate class 1; class 2 has zero distance weights.
        loss_fn = DistanceWeightedCELoss()
        loss = loss_fn(labels, logits, dtm=dtm, alpha=0.0)
        gradient = torch.autograd.grad(loss, logits)[0].flatten()
        rest = torch.tensor([0.0, -2.0]).softmax(0)
        scale = 0.5 / (1.0 + loss_fn.avoid_division_by_zero)
        expected = scale * torch.tensor([-rest[0], 1.0, -rest[1]])
        torch.testing.assert_close(gradient, expected, rtol=2e-6, atol=2e-7)
        assert torch.isfinite(loss)

    @pytest.mark.parametrize("n_classes", [2, 3, 5])
    @pytest.mark.parametrize("exclude_background", [False, True])
    def test_distance_gradient_matches_probability_reference(self, n_classes, exclude_background):
        """Ordinary-range full gradients match the mathematical probability-space BCE."""
        torch.manual_seed(21)
        y_true, y_pred, dtm = _make_mock_data(n_classes=n_classes, size=4)
        y_pred.requires_grad_()
        loss_fn = DistanceWeightedCELoss(exclude_background=exclude_background, power=2.0)
        actual = loss_fn(y_true, y_pred, dtm=dtm, alpha=0.0)
        expected = _expected_distance_term(
            y_true, y_pred, dtm, loss_fn.power, loss_fn.avoid_division_by_zero
        )
        ga = torch.autograd.grad(actual, y_pred, retain_graph=True)[0]
        ge = torch.autograd.grad(expected, y_pred)[0]
        torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(ga, ge, rtol=2e-5, atol=2e-8)

    def test_zero_weights_with_saturated_logits_stay_finite(self):
        logits = torch.tensor([0.0, 100.0]).reshape(1, 2, 1, 1, 1).requires_grad_()
        labels = torch.zeros(1, 1, 1, 1, 1, dtype=torch.long)
        loss = DistanceWeightedCELoss()(labels, logits, dtm=torch.zeros_like(logits), alpha=0.0)
        gradient = torch.autograd.grad(loss, logits)[0]
        assert loss.item() == 0.0
        assert torch.equal(gradient, torch.zeros_like(gradient))
