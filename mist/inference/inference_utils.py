"""Utility functions for MIST inference modules."""

import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import SimpleITK as sitk
import torch

from mist.analyze_data import analyzer_utils
from mist.inference.inference_constants import InferenceConstants as ic
from mist.models import model_loader
from mist.utils import sitk_io


def get_default_device() -> str:
    """Return the default inference device ("cuda" if available, else "cpu").

    "cuda" here also covers AMD ROCm GPUs: PyTorch's ROCm build reuses the
    same torch.cuda namespace and "cuda" device string as a compatibility
    shim, so torch.cuda.is_available() is True there too.
    """
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_device(device_str: str) -> torch.device:
    """Resolve a device string (e.g. 'cpu', 'cuda', '0') to a torch.device.

    Shared by every entrypoint that takes a --device flag (mist_predict,
    mist_finalize) so device resolution/fallback behavior stays consistent.

    Args:
        device_str: Device specification: "cpu", "cuda" (also targets AMD
            ROCm GPUs -- see get_default_device()'s docstring), or a CUDA
            index (e.g. "0").

    Returns:
        The resolved device. Falls back to CPU with a warning if CUDA/ROCm
        (or the requested CUDA index) isn't actually available.

    Raises:
        ValueError: If device_str isn't "cpu", "cuda", or a valid integer.
    """
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        warnings.warn(
            "No CUDA or ROCm device available; falling back to CPU. Pass "
            "--device cpu explicitly to silence this.",
            stacklevel=2,
        )
        return torch.device("cpu")
    # Numeric (CUDA index) case.
    try:
        idx = int(device_str)
    except ValueError as e:
        raise ValueError(f"Invalid device specification: {device_str}") from e

    if torch.cuda.is_available() and idx < torch.cuda.device_count():
        return torch.device(f"cuda:{idx}")

    warnings.warn(f"CUDA device {idx} not available; falling back to CPU.", stacklevel=2)
    return torch.device("cpu")


def decrop_from_fg(
    image: sitk.Image,
    fg_bbox: dict[str, int],
) -> sitk.Image:
    """Decrop image to original size using foreground bounding box.

    Args:
        image: SimpleITK image object.
        fg_bbox: Foreground bounding box.

    Returns:
        Decropped SimpleITK image object.
    """
    # The bounding box indices are inclusive, so the right padding along each
    # axis is: og_size - end - 1. Equivalently: (og_size - end) - 1. The -1
    # accounts for the fact that `x_end` is the last included voxel index,
    # not a one-past-the-end pointer.
    lower_padding = [
        np.max([0, fg_bbox["x_start"]]),
        np.max([0, fg_bbox["y_start"]]),
        np.max([0, fg_bbox["z_start"]]),
    ]
    upper_padding = [
        np.max([0, fg_bbox["x_og_size"] - fg_bbox["x_end"]]) - 1,
        np.max([0, fg_bbox["y_og_size"] - fg_bbox["y_end"]]) - 1,
        np.max([0, fg_bbox["z_og_size"] - fg_bbox["z_end"]]) - 1,
    ]
    return sitk_io.pad_image(image, lower_padding, upper_padding, constant=0.0)


def back_to_original_space(
    raw_prediction: npt.NDArray[Any],
    original_image: sitk.Image,
    target_spacing: tuple[float, float, float],
    training_labels: list[int],
    foreground_bounding_box: dict[str, Any] | None,
) -> sitk.Image:
    """Place 3D prediction back into original image space.

    All predictions are natively in RAI orientation, possibly cropped to the
    foreground, and in the target spacing. This function will place the
    prediction back into the original image space by reorienting, resampling,
    possibly padding back to the original size, using the original image
    as the physical reference grid.

    Args:
        raw_prediction: The prediction to place back into the original image
            space. This should be a numpy array.
        original_image: The original SimpleITK image.
        target_spacing: The spacing used for training. This can be found in the
            MIST configuration JSON file.
        training_labels: List of training labels in the dataset. This is used to
            resample the mask back to the original image space.
        foreground_bounding_box: The foreground bounding box. If we crop images
            as part of preprocessing, we need to pad back to the original size.
            The foreground bounding box is a dictionary with the following keys
            and values:
                - x_start: The starting x coordinate of the bounding box.
                - y_start: The starting y coordinate of the bounding box.
                - z_start: The starting z coordinate of the bounding box.
                - x_end: The ending x coordinate of the bounding box.
                - y_end: The ending y coordinate of the bounding box.
                - z_end: The ending z coordinate of the bounding box.
                - x_og_size: The original x size of the image.
                - y_og_size: The original y size of the image.
                - z_og_size: The original z size of the image.
            The bounding box dictionary has the necessary information to
            appropriately pad the prediction back to the original size.

    Returns:
        The prediction in the original image space, as a SimpleITK image.
    """
    # Use the same reference-grid restoration for discrete masks, interpolating
    # each one-hot label before argmax as resample_mask does.
    return labels_from_probabilities_in_original_space(
        ((raw_prediction == label).astype(np.float32) for label in training_labels),
        original_image,
        target_spacing,
        foreground_bounding_box,
    )


def _original_space_size(
    original_image: sitk.Image,
    foreground_bounding_box: dict[str, Any] | None,
) -> list[int]:
    """Return the size to resample a prediction to before decropping.

    This is the foreground bounding box's size if images were cropped to the
    foreground, and the original image's size otherwise.
    """
    if foreground_bounding_box is not None:
        new_size = [
            foreground_bounding_box["x_end"] - foreground_bounding_box["x_start"] + 1,
            foreground_bounding_box["y_end"] - foreground_bounding_box["y_start"] + 1,
            foreground_bounding_box["z_end"] - foreground_bounding_box["z_start"] + 1,
        ]
    else:
        new_size = original_image.GetSize()
    return np.array(new_size, dtype="int").tolist()


def _channel_to_original_space(
    channel: npt.NDArray[Any],
    original_image: sitk.Image,
    target_spacing: tuple[float, float, float],
    foreground_bounding_box: dict[str, Any] | None,
    interpolator: int,
) -> sitk.Image:
    """Restore one canonical channel directly onto the original physical grid.

    Args:
        channel: One channel of a probability volume, of shape (D, H, W).
        original_image: The original SimpleITK image.
        target_spacing: The spacing used for training.
        foreground_bounding_box: The foreground bounding box, or None. See
            back_to_original_space for the expected keys.
        interpolator: SimpleITK interpolator for the resampling step.

    Returns:
        The channel in the original image's size, as a SimpleITK image.
    """
    # Reproduce preprocessing's canonical permutation/flips from a one-voxel
    # image. Only the direction determines these operations; using a probe
    # avoids copying the original volume for every probability channel.
    probe = sitk.Image([1, 1, 1], sitk.sitkUInt8)
    probe.SetDirection(original_image.GetDirection())
    orienter = sitk.DICOMOrientImageFilter()
    # SimpleITK LPS is MIST/ANTs RAI; see sitk_io.reorient_image.
    orienter.SetDesiredCoordinateOrientation("LPS")
    canonical_probe = orienter.Execute(probe)

    index = [0, 0, 0]
    if foreground_bounding_box is not None:
        index = [int(foreground_bounding_box[f"{axis}_start"]) for axis in "xyz"]
    output_size = _original_space_size(original_image, foreground_bounding_box)
    canonical_index = index.copy()
    for native_axis, flipped in zip(
        orienter.GetPermuteOrder(), orienter.GetFlipAxes(), strict=True
    ):
        if flipped:
            canonical_index[native_axis] += output_size[native_axis] - 1

    # Preprocessing resets direction to identity before resampling, preserving
    # canonical origin and sampling in index axes. Reattach the canonical
    # direction here, including obliquity, to recover those physical locations.
    channel_image = sitk_io.image_from_array(
        channel,
        spacing=target_spacing,
        origin=original_image.TransformIndexToPhysicalPoint(canonical_index),
        direction=canonical_probe.GetDirection(),
    )

    # Sample the actual original (or cropped original) voxel grid. Reversing
    # the resampled array first would anchor a flipped axis to its rounded new
    # extent rather than the original extent, displacing thick-slice scans.
    channel_image = sitk.Resample(
        channel_image,
        size=output_size,
        transform=sitk.Transform(),
        interpolator=interpolator,
        outputOrigin=original_image.TransformIndexToPhysicalPoint(index),
        outputSpacing=original_image.GetSpacing(),
        outputDirection=original_image.GetDirection(),
        defaultPixelValue=0.0,
        outputPixelType=sitk.sitkFloat32,
    )

    # Appropriately pad back to original size if necessary.
    if foreground_bounding_box is not None:
        channel_image = decrop_from_fg(channel_image, foreground_bounding_box)
    return channel_image


def probabilities_back_to_original_space(
    raw_probabilities: npt.NDArray[Any],
    original_image: sitk.Image,
    target_spacing: tuple[float, float, float],
    foreground_bounding_box: dict[str, Any] | None,
) -> sitk.Image:
    """Place a per-class probability volume back into original image space.

    Mirrors back_to_original_space, but restores a continuous, multi-channel
    (C, D, H, W) probability volume (the pre-argmax softmax output) instead
    of a single discrete label mask. Each channel is resampled independently
    onto the original physical grid with continuous B-spline interpolation.
    The restored channels are merged into one multi-component image instead
    of being collapsed with argmax.

    Args:
        raw_probabilities: The per-class probability volume to place back
            into the original image space, of shape (C, D, H, W).
        original_image: The original SimpleITK image.
        target_spacing: The spacing used for training. This can be found in
            the MIST configuration JSON file.
        foreground_bounding_box: The foreground bounding box. If we crop
            images as part of preprocessing, we need to pad back to the
            original size. See back_to_original_space for the expected keys.

    Returns:
        A multi-component SimpleITK image of shape (D, H, W, C), in the
        original image's space, spacing, orientation, and header, with
        channels in the same order as raw_probabilities.
    """
    restored_channels = [
        _channel_to_original_space(
            channel,
            original_image,
            target_spacing,
            foreground_bounding_box,
            interpolator=sitk.sitkBSpline,
        )
        for channel in raw_probabilities
    ]

    # Merge the restored channels into one multi-component image and copy
    # the original image's header (spacing, origin, direction) onto it.
    probabilities = sitk_io.merge_channels(restored_channels)
    probabilities.SetSpacing(original_image.GetSpacing())
    probabilities.SetOrigin(original_image.GetOrigin())
    probabilities.SetDirection(original_image.GetDirection())
    return probabilities


def labels_from_probabilities_in_original_space(
    raw_probabilities: Iterable[npt.NDArray[Any]],
    original_image: sitk.Image,
    target_spacing: tuple[float, float, float],
    foreground_bounding_box: dict[str, Any] | None,
) -> sitk.Image:
    """Resample probabilities to original space, then take the argmax.

    The alternative to back_to_original_space, which takes the argmax at the
    training spacing and resamples the resulting labels. Here each class's
    probabilities are resampled with linear interpolation (as nnU-Net does)
    and the label is chosen at the original resolution, so boundaries use
    the network's confidence rather than an upsampled label map.

    The argmax is computed one channel at a time, so only two volumes at the
    original resolution are held in memory regardless of the number of
    classes. Ties go to the lower class index, as with numpy.argmax.

    Args:
        raw_probabilities: Per-class probability channels at the training
            spacing, as a (C, D, H, W) array or an iterable of channels.
        original_image: The original SimpleITK image.
        target_spacing: The spacing used for training.
        foreground_bounding_box: The foreground bounding box, or None. See
            back_to_original_space for the expected keys.

    Returns:
        The discrete prediction (training labels 0..C-1) in the original
        image space, as a SimpleITK image.
    """
    best_probability = None
    labels = None
    for class_index, channel in enumerate(raw_probabilities):
        channel_image = _channel_to_original_space(
            channel,
            original_image,
            target_spacing,
            foreground_bounding_box,
            interpolator=sitk.sitkLinear,
        )
        probability = sitk_io.array_from_image(channel_image)
        if best_probability is None:
            best_probability = probability
            labels = np.zeros(probability.shape, dtype=np.float32)
        else:
            better = probability > best_probability
            best_probability[better] = probability[better]
            labels[better] = class_index

    return sitk_io.new_image_like(original_image, labels)


def load_test_time_models(
    models_dir: str,
    mist_config: dict,
    device: str | torch.device | None = None,
) -> list[Callable[[torch.Tensor], torch.Tensor]]:
    """Load one or more models for test-time inference.

    This function loads all models matching the pattern `fold_*.pt` in the
    specified directory. The model configuration is read from the MIST
    configuration file under the "model" key.

    The function will validate the existence of the model directory and ensure
    that at least one model checkpoint file is found.

    Args:
        models_dir: Path to directory with `fold_*.pt` model weights.
        mist_config: MIST configuration dictionary.
        device: Device to load the models onto. If None, defaults to CUDA if
            available, otherwise CPU.

    Returns:
        List of loaded PyTorch models, ready for inference.

    Raises:
        FileNotFoundError: If model config or model files are missing.
        ValueError: If no model checkpoint files are found.
    """
    # Set the device if not provided.
    device = device or get_default_device()

    # Ensure the models directory and config file exist.
    models_path = Path(models_dir)
    if not models_path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {models_path}")

    # Find all model checkpoint files matching fold_*.pt
    pt_files = sorted(models_path.glob("fold_*.pt"))
    pt_files = [f for f in pt_files if not f.name.startswith(".")]

    # Raise an error if no model files are found.
    if not pt_files:
        raise ValueError(f"No model checkpoints found in {models_path}, (expected fold_*.pt)")

    models = []
    for model_path in pt_files:
        model_path = str(model_path)
        model = model_loader.load_model_from_config(model_path, mist_config)
        models.append(model.to(device).eval())
    return models


def remap_mask_labels(
    mask_npy: npt.NDArray[Any],
    original_labels: list[int],
) -> npt.NDArray[Any]:
    """Remap label indices in a predicted mask to their original values.

    Args:
        mask_npy: A numpy array containing class indices (i.e., 0, 1, 2, 3).
        original_labels: A list mapping each index to the true label value
            (i.e., [0, 1, 2, 4]).

    Returns:
        A new numpy array with label values remapped to match the original
            dataset.
    """
    remapped_mask = np.zeros_like(mask_npy)
    for i, label in enumerate(original_labels):
        remapped_mask[mask_npy == i] = label
    return remapped_mask


def validate_inference_images(
    patient_dict: dict[str, str],
) -> tuple[sitk.Image, list[str]]:
    """Validate all images listed in the patient dictionary.

    Ensures that each image file exists, is a valid 3D image, and that all
    images (if multiple) are spatially compatible with the anchor image.

    Args:
        patient_dict: Dictionary containing image paths, with optional metadata
            like 'id', 'mask', or 'fold' (ignored).

    Returns:
        anchor_image: The anchor image (first image in the list) as a
            SimpleITK image if all checks pass.
        image_paths: A list of image paths for further processing if all
            checks pass.

    Raises:
        FileNotFoundError: If any image file is missing.
        ValueError: If any image is not 3D or if headers do not match.
    """
    if "id" not in patient_dict:
        raise ValueError("Patient dictionary must contain an 'id' field.")

    image_paths = [v for k, v in patient_dict.items() if k not in ic.PATIENT_DF_IGNORED_COLUMNS]

    if len(image_paths) == 0:
        raise ValueError(f"No image paths found for patient {patient_dict['id']}.")

    # Check all files exist.
    for image_path in image_paths:
        if not Path(image_path).is_file():
            raise FileNotFoundError(f"Image file not found: {Path(image_path).name}")

    # Load anchor image. Check if it is 3D before proceeding.
    anchor_filename = Path(image_paths[0]).name
    anchor_header = sitk_io.read_image_header(image_paths[0])
    if not analyzer_utils.is_image_3d(anchor_header):
        raise ValueError(f"Anchor image is not 3D: {anchor_filename}")
    anchor_image = sitk_io.read_image(image_paths[0])

    # Check header compatibility for additional modalities.
    for image_path in image_paths[1:]:
        current_filename = Path(image_path).name
        current_header = sitk_io.read_image_header(image_path)
        if not analyzer_utils.is_image_3d(current_header):
            raise ValueError(f"Image is not 3D: {current_filename}")

        if not analyzer_utils.compare_headers(anchor_header, current_header):
            raise ValueError(
                f"Image headers do not match: {anchor_filename} and {current_filename}"
            )
    return anchor_image, image_paths


def validate_paths_dataframe(dataframe: pd.DataFrame) -> None:
    """Validate that the input dataframe for inference.

    We want to make sure that the dataframe contains an 'id' column and at least
    one other column with valid NIfTI file paths.

    Args:
        dataframe: DataFrame to validate.

    Raises:
        ValueError: If required columns are missing or criteria not met.
    """
    if "id" not in dataframe.columns:
        raise ValueError("The dataframe must contain an 'id' column.")

    nifti_columns = []

    for col in dataframe.columns:
        if col == "id":
            continue
        series = dataframe[col].astype(str)
        if series.apply(lambda x: x.endswith(".nii") or x.endswith(".nii.gz")).all():
            nifti_columns.append(col)

    if not nifti_columns:
        raise ValueError(
            "The dataframe must contain at least one column with valid NIfTI "
            "file paths (.nii or .nii.gz). No such columns found among: "
            f"{list(dataframe.columns)}"
        )
