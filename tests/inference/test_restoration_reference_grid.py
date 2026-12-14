"""Regression tests for physical-grid restoration after MIST preprocessing."""

import itertools

import numpy as np
import pytest
import SimpleITK as sitk

from mist.inference import inference_utils as iu
from mist.preprocessing import preprocess, preprocessing_utils
from mist.utils import sitk_io


def _directions():
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            yield np.eye(3)[:, permutation] @ np.diag(signs)


def _preprocessed_truth(original, spacing, bbox):
    image = original
    if bbox is not None:
        image = preprocessing_utils.crop_to_fg(image, bbox)
    image = sitk_io.reorient_image(image, "RAI")
    image.SetDirection(tuple(np.eye(3).flatten()))
    image = preprocess.resample_mask(image, [0, 1, 2], spacing)
    return sitk_io.array_from_image(image)


@pytest.mark.parametrize("direction", list(_directions()))
@pytest.mark.parametrize("cropped", [False, True])
def test_all_signed_axis_permutations_restore_thick_slice_labels(direction, cropped):
    """Every signed permutation restores coarse native voxels at their centers."""
    truth = np.zeros((12, 16, 18), dtype=np.uint8)
    truth[3:9, 4:12, 5:14] = 1
    truth[5:8, 7:10, 8:11] = 2
    original = sitk_io.image_from_array(
        truth, spacing=(5.0, 2.0, 1.0), origin=(-23.0, 47.0, 130.0), direction=direction
    )
    bbox = None
    if cropped:
        bbox = dict(
            x_start=2,
            x_end=9,
            y_start=3,
            y_end=13,
            z_start=4,
            z_end=15,
            x_og_size=12,
            y_og_size=16,
            z_og_size=18,
        )
    spacing = (1.0, 1.0, 1.0)
    label = _preprocessed_truth(original, spacing, bbox)
    result = iu.labels_from_probabilities_in_original_space(
        ((label == value).astype(np.float32) for value in range(3)), original, spacing, bbox
    )
    np.testing.assert_array_equal(sitk_io.array_from_image(result), truth)
    assert result.GetSize() == original.GetSize()
    np.testing.assert_allclose(result.GetOrigin(), original.GetOrigin())
    np.testing.assert_allclose(result.GetSpacing(), original.GetSpacing())
    np.testing.assert_allclose(result.GetDirection(), original.GetDirection())


@pytest.mark.parametrize("cropped", [False, True])
@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (5.0, 2.0, 1.0)])
@pytest.mark.parametrize("export", ["labels", "probabilities", "discrete"])
def test_oblique_permuted_grid_round_trip(cropped, spacing, export):
    """Reattaching the canonical oblique direction preserves the original grid."""
    angle = np.deg2rad(17.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    direction = rotation @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    truth = np.zeros((12, 16, 18), dtype=np.uint8)
    truth[3:9, 4:12, 5:14] = 1
    truth[5:8, 7:10, 8:11] = 2
    # Match the coarse spacing to the flipped native axis, and keep the other
    # axes at 1 mm so both target grids sample original centers exactly.
    original = sitk_io.image_from_array(
        truth, spacing=(5.0, 1.0, 1.0), origin=(-23.0, 47.0, 130.0), direction=direction
    )
    bbox = None
    if cropped:
        bbox = dict(
            x_start=2,
            x_end=9,
            y_start=3,
            y_end=13,
            z_start=4,
            z_end=15,
            x_og_size=12,
            y_og_size=16,
            z_og_size=18,
        )
    # The canonical coarse axis is Z, after reorientation.
    target = (1.0, 1.0, spacing[0])
    label = _preprocessed_truth(original, target, bbox)
    if export == "discrete":
        result = iu.back_to_original_space(label, original, target, [0, 1, 2], bbox)
        restored = sitk_io.array_from_image(result)
    else:
        probabilities = np.stack([(label == value).astype(np.float32) for value in range(3)])
        if export == "labels":
            result = iu.labels_from_probabilities_in_original_space(
                probabilities, original, target, bbox
            )
            restored = sitk_io.array_from_image(result)
        else:
            result = iu.probabilities_back_to_original_space(probabilities, original, target, bbox)
            restored = sitk.GetArrayFromImage(result).argmax(axis=-1).T
    np.testing.assert_array_equal(restored, truth)
    np.testing.assert_allclose(result.GetOrigin(), original.GetOrigin())
    np.testing.assert_allclose(result.GetDirection(), original.GetDirection())


def test_same_grid_probabilities_preserve_values():
    """Nonzero origins must not perturb continuous probabilities on an exact grid."""
    rng = np.random.default_rng(72)
    probabilities = rng.random((3, 8, 9, 10), dtype=np.float32)
    original = sitk_io.image_from_array(
        np.zeros((8, 9, 10), dtype=np.uint8), origin=(-103.0, 77.0, 45.0)
    )
    result = iu.probabilities_back_to_original_space(probabilities, original, (1.0, 1.0, 1.0), None)
    restored = sitk.GetArrayFromImage(result).transpose(3, 2, 1, 0)
    np.testing.assert_allclose(restored, probabilities, atol=1.0e-6)


@pytest.mark.parametrize("cropped", [False, True])
@pytest.mark.parametrize("interpolator", [sitk.sitkLinear, sitk.sitkBSpline])
def test_continuous_channel_matches_full_reference_image(cropped, interpolator):
    """Check the metadata-only probe against a full-image physical-grid oracle."""
    angle = np.deg2rad(23.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    direction = rotation @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    original = sitk_io.image_from_array(
        np.zeros((20, 17, 15), dtype=np.float32),
        spacing=(3.3, 1.13, 0.61),
        origin=(121.0, -77.0, 34.0),
        direction=direction,
    )
    bbox = None
    reference = original
    if cropped:
        bbox = dict(
            x_start=2,
            x_end=16,
            y_start=1,
            y_end=14,
            z_start=3,
            z_end=12,
            x_og_size=20,
            y_og_size=17,
            z_og_size=15,
        )
        reference = preprocessing_utils.crop_to_fg(original, bbox)
    canonical = sitk_io.reorient_image(reference, "RAI")
    target = (0.78, 0.8, 1.5)
    shape = np.round(
        np.asarray(canonical.GetSize()) * np.asarray(canonical.GetSpacing()) / target
    ).astype(int)
    channel = np.random.default_rng(105).random(tuple(shape), dtype=np.float32)
    source = sitk_io.image_from_array(
        channel, spacing=target, origin=canonical.GetOrigin(), direction=canonical.GetDirection()
    )
    expected_image = sitk.Resample(
        source, reference, sitk.Transform(), interpolator, 0.0, sitk.sitkFloat32
    )
    expected = sitk_io.array_from_image(expected_image)
    if cropped:
        padded = np.zeros(original.GetSize(), dtype=np.float32)
        padded[2:17, 1:15, 3:13] = expected
        expected = padded
    result = iu._channel_to_original_space(channel, original, target, bbox, interpolator)
    np.testing.assert_allclose(sitk_io.array_from_image(result), expected, atol=1.0e-6)
    np.testing.assert_allclose(result.GetOrigin(), original.GetOrigin())
    np.testing.assert_allclose(result.GetDirection(), original.GetDirection())
