"""Preprocessing functions for medical images and masks."""

import argparse
import concurrent.futures
import math
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import SimpleITK as sitk

from mist.analyze_data import analyzer_utils
from mist.preprocessing import foreground_locations, preprocessing_utils
from mist.preprocessing.preprocessing_constants import PreprocessingConstants as pc

# MIST imports.
from mist.utils import data_format, io, progress_bar, sitk_io
from mist.utils.console import (
    print_info,
    print_section_header,
    print_success,
    print_warning,
)


def resample_image(
    img_sitk: sitk.Image,
    target_spacing: tuple[float, float, float],
    new_size: tuple[int, int, int] | None = None,
    interpolator: int = sitk.sitkBSpline,
) -> sitk.Image:
    """Resample an image to a target spacing.

    Args:
        img_sitk: Image as a SimpleITK image.
        target_spacing: Target spacing as a tuple.
        new_size: New size of the image as a tuple or None.
        interpolator: SimpleITK interpolator for the final resampling step.
            Defaults to B-spline; probabilities use linear interpolation.

    Returns:
        Resampled image as a SimpleITK image.

    Raises:
        ValueError: If the low resolution axis is not an integer when
            resampling an anisotropic image.
    """
    # Get new size if not provided. This is done to ensure that the image
    # is resampled to the correct dimensions.
    if new_size is None:
        new_size = analyzer_utils.get_resampled_image_dimensions(
            img_sitk.GetSize(), img_sitk.GetSpacing(), target_spacing
        )

    # Check if the image is anisotropic.
    anisotropic_results = preprocessing_utils.check_anisotropic(img_sitk)

    # If the image is anisotropic, we need to use an intermediate resampling
    # step to avoid artifacts. This step uses nearest neighbor interpolation
    # to resample the image to its new size along the low resolution axis.
    if anisotropic_results["is_anisotropic"]:
        if not isinstance(anisotropic_results["low_resolution_axis"], int):
            raise ValueError("The low resolution axis must be an integer.")
        img_sitk = preprocessing_utils.aniso_intermediate_resample(
            img_sitk,
            new_size,
            target_spacing,
            int(anisotropic_results["low_resolution_axis"]),
        )

    # Resample the image to the target spacing (B-spline by default).
    img_sitk = sitk.Resample(
        img_sitk,
        size=np.array(new_size).tolist(),
        transform=sitk.Transform(),
        interpolator=interpolator,
        outputOrigin=img_sitk.GetOrigin(),
        outputSpacing=target_spacing,
        outputDirection=img_sitk.GetDirection(),
        defaultPixelValue=0,
        outputPixelType=img_sitk.GetPixelID(),
    )
    return img_sitk


def resample_mask(
    mask_sitk: sitk.Image,
    labels: list[int],
    target_spacing: tuple[float, float, float],
    new_size: tuple[int, int, int] | None = None,
) -> sitk.Image:
    """Resample a mask to a target spacing.

    Args:
        mask_sitk: Mask as a SimpleITK image.
        labels: List of labels in the dataset.
        target_spacing: Target spacing as a tuple.
        new_size: New size of the mask as a tuple or None.

    Returns:
        Resampled mask as a SimpleITK image.

    Raises:
        ValueError: If the low resolution axis is not an integer when
            resampling an anisotropic mask.
    """
    # Get mask as a series of onehot encoded series of sitk images.
    masks_sitk = preprocessing_utils.make_onehot(mask_sitk, labels)
    if new_size is None:
        new_size = analyzer_utils.get_resampled_image_dimensions(
            masks_sitk[0].GetSize(), masks_sitk[0].GetSpacing(), target_spacing
        )

    # Check if the mask is anisotropic. Only do this for the first mask.
    anisotropic_results = preprocessing_utils.check_anisotropic(masks_sitk[0])

    # Resample each mask in the series. If the mask is anisotropic, we
    # need to use an intermediate resampling step to avoid artifacts. This
    # step uses nearest neighbor interpolation to resample the mask to its
    # new size along the low resolution axis.
    for i in range(len(labels)):
        if anisotropic_results["is_anisotropic"]:
            if not isinstance(anisotropic_results["low_resolution_axis"], int):
                raise ValueError("The low resolution axis must be an integer.")
            masks_sitk[i] = preprocessing_utils.aniso_intermediate_resample(
                masks_sitk[i],
                new_size,
                target_spacing,
                anisotropic_results["low_resolution_axis"],
            )

        # Use linear interpolation for each mask in the series. We use
        # linear interpolation to avoid artifacts in the mask.
        masks_sitk[i] = sitk.Resample(
            masks_sitk[i],
            size=np.array(new_size).tolist(),
            transform=sitk.Transform(),
            interpolator=sitk.sitkLinear,
            outputOrigin=masks_sitk[i].GetOrigin(),
            outputSpacing=target_spacing,
            outputDirection=masks_sitk[i].GetDirection(),
            defaultPixelValue=0,
            outputPixelType=masks_sitk[i].GetPixelID(),
        )

    # Join the series of onehot masks into a single (x, y, z, label) array --
    # sitk.GetArrayFromImage on the joined series gives (label, z, y, x), and
    # the full-axis .T reverses every axis at once to (x, y, z, label),
    # matching ants' own numpy() convention (the same trick used throughout
    # sitk_io.py) -- then argmax over the label axis picks the winning label
    # per voxel.
    combined = sitk.GetArrayFromImage(sitk.JoinSeries(masks_sitk)).T
    mask_arr = np.argmax(combined, axis=-1).astype(np.float32)

    # Set the target spacing, origin, and direction for the mask. Origin and
    # direction come from the pre-resample mask, matching every individual
    # label's resample call above (each used outputOrigin=<pre-resample
    # origin>), so the combined mask's origin is unchanged by resampling.
    return sitk_io.image_from_array(
        mask_arr,
        spacing=target_spacing,
        origin=mask_sitk.GetOrigin(),
        direction=mask_sitk.GetDirection(),
    )


def window_and_normalize(
    image: npt.NDArray[Any],
    config: dict[str, Any],
) -> npt.NDArray[Any]:
    """Window and normalize an image.

    Args:
        image: Image as a numpy array.
        config: Dictionary with information from the MIST configuration file
            (config.json). This file contains information about the modality,
            window range, and normalization parameters.

    Returns:
        Normalized image as a numpy array.
    """
    # Get the nonzero values in the image if necessary. In the case that the
    # images in a dataset are sparse enough, we may want to only normalize
    # the nonzero values. Additionally, we will only use the nonzero values
    # to compute the mean and standard deviation if not already given as
    # global parameters (i.e, for CT images).
    if config["preprocessing"]["normalize_with_nonzero_mask"]:
        nonzero_mask = (image != 0).astype(np.float32)
        nonzeros = image[nonzero_mask != 0]

    # Normalize the image based on the modality.
    # For CT images, we use precomputed window ranges and normalization
    # parameters.
    if config["dataset_info"]["modality"] == "ct":
        # Get window range and normalization parameters from config file.
        lower = config["preprocessing"]["ct_normalization"]["window_min"]
        upper = config["preprocessing"]["ct_normalization"]["window_max"]

        # Get mean and standard deviation from config file if given.
        mean = config["preprocessing"]["ct_normalization"]["z_score_mean"]
        std = config["preprocessing"]["ct_normalization"]["z_score_std"]
    else:
        # For all other modalities, we clip with the 0.5 and 99.5 percentiles
        # values of either the entire image or the nonzero values.
        if config["preprocessing"]["normalize_with_nonzero_mask"] and len(nonzeros) > 0:
            # Compute the window range based on the 0.5 and 99.5 percentiles
            # of the nonzero values.
            lower = np.percentile(nonzeros, pc.WINDOW_PERCENTILE_LOW)
            upper = np.percentile(nonzeros, pc.WINDOW_PERCENTILE_HIGH)

            # Compute the mean and standard deviation of the nonzero values.
            mean = np.mean(nonzeros)
            std = np.std(nonzeros)
        else:
            # Window image based on the 0.5 and 99.5 percentiles of the entire
            # image.
            lower = np.percentile(image, pc.WINDOW_PERCENTILE_LOW)
            upper = np.percentile(image, pc.WINDOW_PERCENTILE_HIGH)

            # Get mean and standard deviation of the entire image.
            mean = np.mean(image)
            std = np.std(image)

    # Window the image based on the lower and upper values.
    image = np.clip(image, lower, upper)

    # Normalize the image based on the mean and standard deviation.
    # Guard against std=0 (e.g. constant or all-zero images).
    if std == 0:
        return np.zeros_like(image, dtype=np.float32)
    image = (image - mean) / std

    # Apply nonzero mask if necessary.
    if config["preprocessing"]["normalize_with_nonzero_mask"]:
        image *= nonzero_mask

    return image.astype(np.float32)


def compute_dtm(
    mask_sitk: sitk.Image,
    labels: list[int],
    normalize_dtm: bool,
) -> npt.NDArray[Any]:
    """Compute distance transform map (DTM) for a mask.

    Distances are in millimetres, from the mask's voxel spacing, so they are
    the same physical distance along every axis on anisotropic data. They are
    negative inside each label and positive outside.

    Args:
        mask_sitk: Mask as a SimpleITK image.
        labels: List of labels in the dataset.
        normalize_dtm: Normalize the output DTM to be between -1 and 1.

    Returns:
        dtm: DTM for each label in mask as a 4D numpy array.
    """
    # Initialize the list of distance transform maps.
    dtms_sitk = []

    # Get the one-hot encoded masks as a list of SimpleITK images.
    masks_sitk = preprocessing_utils.make_onehot(mask_sitk, labels)

    for mask in masks_sitk:
        # Start with case that the mask for the label is non-empty.
        if preprocessing_utils.sitk_get_sum(mask) != 0:
            # Compute the DTM for the current mask.
            dtm_i = sitk.SignedMaurerDistanceMap(
                sitk.Cast(mask, sitk.sitkUInt8),
                squaredDistance=False,
                useImageSpacing=True,
            )

            # Normalize the DTM if necessary.
            if normalize_dtm:
                # Separate the negative (interior) and positive (exterior)
                # parts.
                dtm_int = sitk.Cast((dtm_i < 0), sitk.sitkFloat32)
                dtm_int *= dtm_i
                int_min, _ = preprocessing_utils.sitk_get_min_max(dtm_int)

                dtm_ext = sitk.Cast((dtm_i > 0), sitk.sitkFloat32)
                dtm_ext *= dtm_i
                _, ext_max = preprocessing_utils.sitk_get_min_max(dtm_ext)

                # Safeguard against division by zero.
                # If ext_max is zero, then there are no positive distances.
                # Similarly, if int_min is zero, then there are no negative
                # distances.
                if ext_max == 0:
                    # Avoid division by zero; this effectively leaves dtm_ext
                    # unchanged.
                    ext_max = 1
                if int_min == 0:
                    # Avoid division by zero; this effectively leaves dtm_int
                    # unchanged.
                    int_min = -1

                dtm_i = (dtm_ext / ext_max) - (dtm_int / int_min)
        else:
            # Handle the case of an empty mask.
            mask_depth = mask.GetDepth()
            mask_width = mask.GetWidth()
            mask_height = mask.GetHeight()
            all_ones_mask = np.ones((mask_depth, mask_height, mask_width))
            if normalize_dtm:
                dtm_i = sitk.GetImageFromArray(all_ones_mask)
            else:
                # The physical length of the volume's diagonal, in mm.
                extent_mm = np.array(mask.GetSize()) * np.array(mask.GetSpacing())
                diagonal_distance = float(np.sqrt(np.sum(extent_mm**2)))
                dtm_i = sitk.GetImageFromArray(diagonal_distance * all_ones_mask)

        # Set the pixel type and spacing for the DTM.
        dtm_i = sitk.Cast(dtm_i, sitk.sitkFloat32)
        dtm_i.SetSpacing(mask.GetSpacing())
        dtm_i.SetOrigin(mask.GetOrigin())
        dtm_i.SetDirection(mask.GetDirection())

        # Append the current DTM to the final list.
        dtms_sitk.append(dtm_i)

    # Join the DTMs into a single (x, y, z, label) array. sitk.GetArrayFromImage
    # on the joined series gives (label, z, y, x); the full-axis .T reverses
    # every axis at once to (x, y, z, label), matching ants' own numpy()
    # convention (the same trick used throughout sitk_io.py).
    dtm = sitk.GetArrayFromImage(sitk.JoinSeries(dtms_sitk)).T
    return dtm


def preprocess_example(
    config: dict,
    image_paths_list: list[str],
    mask_path: str | None = None,
    fg_bbox: dict | None = None,
) -> dict:
    """Preprocessing function for a single example.

    If config['preprocessing']['skip'] is True:
      - Images (and mask) are read as-is and converted directly to numpy.
      - NO reorientation, NO cropping, NO resampling, NO normalization.
      - fg_bbox in the returned dict is always None.
      - (Optionally) compute DTMs if requested and in training mode.

    Else:
      - Reorient to RAI
      - (Optionally) crop to foreground
      - Resample to target spacing
      - Window & normalize images
      - (Optionally) compute DTMs

    This function is used for both training (mask_path provided) and
    inference (mask_path=None). In inference mode mask and dtm are always
    None in the returned dict.

    Args:
        config: Dictionary with information from config.json.
        image_paths_list: List containing paths to images for the example.
        mask_path: Path to segmentation mask. Pass None for inference.
        fg_bbox: Foreground bounding box. Used only when skip=False and
            crop_to_foreground=True. Ignored when skip=True.
    Returns:
        preprocessed_output: Dictionary containing the following keys:
            image: Preprocessed image(s) as a numpy array.
            mask: Segmentation mask as one-hot encoded numpy array, or None
                in inference mode.
            fg_bbox: Foreground bounding box, or None if skip=True or no
                cropping was performed.
            dtm: DTM(s) as a numpy array, or None in inference mode.
    """
    # Set the training flag based on the presence of a mask.
    training = bool(mask_path)

    # Set preprocessing flags.
    skip = config["preprocessing"]["skip"]
    crop = config["preprocessing"]["crop_to_foreground"]
    target_spacing = config["spatial_config"]["target_spacing"]
    compute_dtms = config["preprocessing"]["compute_dtms"]
    normalize_dtms = config["preprocessing"]["normalize_dtms"]
    labels = config["dataset_info"]["labels"]

    # RAI_ANTS_DIRECTION is the identity matrix. Verified empirically (ants
    # 0.6.1 / SimpleITK 2.5.2) that an identity direction matrix means the
    # same thing in both libraries' conventions (see sitk_io.py's note on
    # _ANTS_SITK_ORIENTATION_LETTER_FLIP: the flip only translates
    # orientation-code strings like "RAI", not identity direction matrices),
    # so this doesn't need translating through that table -- it's applied
    # as-is after reorienting to RAI.
    rai_direction = tuple(float(d) for d in pc.RAI_ANTS_DIRECTION.flatten())

    # Read all images.
    images = []
    for i, image_path in enumerate(image_paths_list):
        # Load image as a SimpleITK image.
        image_i = sitk_io.read_image(image_path)

        if not skip:
            # Get foreground mask if necessary.
            if i == 0 and crop and fg_bbox is None:
                fg_bbox = preprocessing_utils.get_fg_mask_bbox(image_i)

            # If cropping is requested, but the foreground bounding box is not
            # provided, raise an error. Otherwise, crop the image to the
            # foreground bounding box.
            if crop:
                if fg_bbox is None:
                    raise ValueError(
                        "Foreground bounding box is required for cropping, but none was provided."
                    )
                image_i = preprocessing_utils.crop_to_fg(image_i, fg_bbox)

            # Put image into standard space.
            image_i = sitk_io.reorient_image(image_i, "RAI")
            image_i.SetDirection(rai_direction)
            if not np.allclose(image_i.GetSpacing(), target_spacing):
                image_i = resample_image(image_i, target_spacing=target_spacing)

        images.append(image_i)

    if training:
        # Read mask if we are in training mode.
        mask = sitk_io.read_image(mask_path)

        if not skip:
            # Crop to foreground.
            if crop:
                mask = preprocessing_utils.crop_to_fg(mask, fg_bbox)

            # Put mask into standard space.
            mask = sitk_io.reorient_image(mask, "RAI")
            mask.SetDirection(rai_direction)
            mask = resample_mask(mask, labels=labels, target_spacing=target_spacing)

        # Compute DTM if requested and cast to float32.
        if compute_dtms:
            dtm = compute_dtm(mask, labels=labels, normalize_dtm=normalize_dtms)
            dtm = dtm.astype(np.float32)
        else:
            dtm = None

        # Add channel axis to mask and cast to uint8.
        mask = np.expand_dims(sitk_io.array_from_image(mask), axis=-1).astype(np.uint8)
    else:
        mask = None
        dtm = None

    # Build the image array from all channels. GetSize() is (x, y, z),
    # matching ants' .shape convention.
    image = np.zeros((*images[0].GetSize(), len(images)), dtype=np.float32)
    for i, image_i in enumerate(images):
        if not skip:
            # Apply windowing and normalization if not skipping preprocessing.
            image[..., i] = window_and_normalize(sitk_io.array_from_image(image_i), config)
        else:
            # skip=True: pure pass-through, just convert to numpy.
            image[..., i] = sitk_io.array_from_image(image_i)

    # Cast image to float32 for consistency.
    image = image.astype(np.float32)
    return {
        "image": image,
        "mask": mask,
        "fg_bbox": fg_bbox if not skip else None,
        "dtm": dtm,
    }


def _foreground_classes_and_rng(
    config: dict, patient_id: str
) -> tuple[list[int], np.random.Generator]:
    """The classes to find foreground locations for, and a per-patient generator.

    The seed depends only on the patient, so reruns find the same locations.
    """
    classes = config["dataset_info"]["labels"][1:]
    return classes, np.random.default_rng(zlib.crc32(patient_id.encode()))


def _preprocess_single_patient(
    config: dict,
    patient: dict,
    image_columns: list[str],
    fg_bbox: dict | None,
    output_dirs: dict[str, Path] | None,
    compute_dtms: bool,
    zarr_output: tuple[str, list[int], bool] | None = None,
) -> str | None:
    """Preprocess a single patient and save outputs to disk.

    Args:
        config: MIST configuration dictionary.
        patient: Row from train_paths.csv as a dictionary.
        image_columns: List of image column names from config.
        fg_bbox: Foreground bounding box dict for this patient, or None.
        output_dirs: Mapping of output type to destination directory, for
            NumPy output. None with zarr_output.
        compute_dtms: Whether to compute and save DTMs.
        zarr_output: For Zarr output, the store, the (x, y, z) chunk shape, and
            whether to store each array as one shard.

    Returns:
        An error message string if processing fails, otherwise None.
    """
    try:
        patient_id = str(patient["id"])
        image_list = [patient[col] for col in image_columns]
        mask = patient["mask"]

        result = preprocess_example(
            config=config,
            image_paths_list=image_list,
            mask_path=mask,
            fg_bbox=fg_bbox,
        )

        return _write_preprocessed_result(
            config, patient_id, result, output_dirs, compute_dtms, zarr_output
        )
    except Exception as exc:  # pylint: disable=broad-except
        return f"Patient {patient['id']}: {exc}"


def _write_preprocessed_result(config, patient_id, result, output_dirs, compute_dtms, zarr_output):
    label = np.ascontiguousarray(result["mask"])
    if zarr_output is not None:
        # A Zarr case is written in one go, locations included, so a
        # failure leaves no half-written case behind.
        classes, rng = _foreground_classes_and_rng(config, patient_id)
        store, chunks, shards = zarr_output
        arrays = {data_format.IMAGE: result["image"], data_format.LABEL: label}
        if compute_dtms and result["dtm"] is not None:
            arrays[data_format.DTM] = result["dtm"]
        data_format.write_zarr_case(
            store,
            patient_id,
            arrays,
            chunks,
            foreground_locations.find(label, classes, rng),
            classes,
            shards=shards,
        )
        return None

    assert output_dirs is not None
    # Save every array in C order. Converting labels to MIST's (x, y, z)
    # order transposes them, and the data loader reads patches with
    # positioned reads only from C-order files.
    patient_npy = f"{patient_id}.npy"
    np.save(output_dirs["images"] / patient_npy, np.ascontiguousarray(result["image"]))
    np.save(output_dirs["labels"] / patient_npy, label)
    if compute_dtms and result["dtm"] is not None:
        np.save(output_dirs["dtms"] / patient_npy, np.ascontiguousarray(result["dtm"]))

    # Find where each class is once here, so training doesn't scan every
    # label.
    classes, rng = _foreground_classes_and_rng(config, patient_id)
    foreground_locations.save(
        output_dirs["foreground"] / f"{patient_id}.npz",
        foreground_locations.find(label, classes, rng),
        classes,
    )

    return None


def preprocess_dataset(args: argparse.Namespace) -> None:
    """Preprocess a MIST compatible dataset.

    Writes NumPy files to --numpy or a Zarr store to --zarr; see
    mist.utils.data_format for both layouts.

    Args:
        args: Namespace object with MIST arguments.

    Raises:
        FileNotFoundError: If configuration file, training paths file, or
            foreground bounding box file is not found.
    """
    results_dir = Path(args.results)

    # Check if configuration file exists and read it.
    config_path = results_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found in {args.results}.")
    config = io.read_json_file(config_path)

    # Check if training paths file exists and read it.
    train_paths_file = results_dir / "train_paths.csv"
    if not train_paths_file.exists():
        raise FileNotFoundError(f"Training paths file not found in {args.results}.")
    df = pd.read_csv(train_paths_file)

    from mist.utils import zarr_config

    if args.compute_dtms:
        config["preprocessing"]["compute_dtms"] = True
    if args.no_preprocess:
        config["preprocessing"]["skip"] = True
    fg_bboxes_file = results_dir / "fg_bboxes.csv"
    if not fg_bboxes_file.exists():
        raise FileNotFoundError(f"Foreground bounding box file not found: {fg_bboxes_file}")
    fg_bboxes = pd.read_csv(fg_bboxes_file)
    fg_bboxes_by_id = {
        row["id"]: {k: v for k, v in row.items() if k != "id"}
        for row in fg_bboxes.to_dict(orient="records")
    }
    prepared = None
    data = data_format.from_args(args)
    output_dirs: dict[str, Path] | None = None
    zarr_output: tuple[str, list[int], bool] | None = None
    if data.format == data_format.ZARR:
        storage = zarr_config.storage_settings(
            config, getattr(args, "zarr_chunks", None), getattr(args, "zarr_shards", None)
        )
        shards = storage["shards"]
        override = None if storage["chunks"] == "auto" else storage["chunks"]
        previous = config.get("planning", {}).get("storage", {})
        if (
            getattr(args, "zarr_chunks", None) is None
            and previous.get("chunks_auto")
            and storage["chunks"] == previous.get("chunks")
        ):
            override = None
        chunks, chunk_source = data_format.chunk_shape(config, override)
        if getattr(args, "zarr_chunks", None) is None and override is not None:
            chunk_source = "config"
        if override is None and config["preprocessing"].get("zarr") and not df.empty:
            from mist.preprocessing import zarr_planning

            def bbox_volume(patient):
                bbox = fg_bboxes_by_id.get(patient["id"], {})
                return math.prod(
                    max(1, bbox.get(f"{axis}_end", 1) - bbox.get(f"{axis}_start", 0) + 1)
                    for axis in ("x", "y", "z")
                )

            if not data_format.is_url(data.location):
                Path(data.location).mkdir(parents=True, exist_ok=True)
            candidates = sorted(df.to_dict(orient="records"), key=bbox_volume)
            patient = candidates[len(candidates) // 2]
            print_info("Preparing a representative case for Zarr storage planning...")
            try:
                result = preprocess_example(
                    config=config,
                    image_paths_list=[patient[col] for col in config["dataset_info"]["images"]],
                    mask_path=patient["mask"],
                    fg_bbox=fg_bboxes_by_id.get(patient["id"])
                    if config["preprocessing"]["crop_to_foreground"]
                    else None,
                )
                prepared = (patient, result)
                arrays = {
                    data_format.IMAGE: result["image"],
                    data_format.LABEL: np.ascontiguousarray(result["mask"]),
                }
                if args.compute_dtms and result["dtm"] is not None:
                    arrays[data_format.DTM] = result["dtm"]
                try:
                    chunks, plan = zarr_planning.plan_storage(config, data, arrays, storage)
                finally:
                    del arrays
                plan["sample_case"] = str(patient["id"])
                plan["chunks_auto"] = True
                config.setdefault("planning", {})["storage"] = plan
                chunk_source = "storage_plan" if plan["status"] == "measured" else "default"
            except Exception as error:
                config.setdefault("planning", {})["storage"] = {
                    "status": "fallback",
                    "reason": type(error).__name__,
                    "chunks": chunks,
                    "chunks_auto": True,
                }
                print_warning(
                    f"Zarr storage planning could not finish ({type(error).__name__}); keeping {chunks}."
                )
        if override is not None:
            config.setdefault("planning", {})["storage"] = {
                "status": "explicit",
                "chunks": chunks,
                "chunks_auto": False,
                "source": chunk_source,
            }
        record = data_format.zarr_record(chunks, chunk_source, shards, storage["codec"])
        data_format.create_zarr_store(data.location, record)
        zarr_config.record_storage(config, record)
        zarr_output = (data.location, chunks, shards)
        print_info(
            f"Writing a Zarr store with {chunks} chunks ({chunk_source}), "
            + ("one shard per array." if shards else "one file per chunk.")
        )
    else:
        # Create output directories for preprocessed images and labels.
        root = Path(data.location)
        output_dirs = {
            "images": root / "images",
            "labels": root / "labels",
            "dtms": root / "dtms",
            "foreground": root / foreground_locations.FOLDER,
        }
        output_dirs["images"].mkdir(parents=True, exist_ok=True)
        output_dirs["labels"].mkdir(parents=True, exist_ok=True)
        output_dirs["foreground"].mkdir(parents=True, exist_ok=True)
        if args.compute_dtms:
            output_dirs["dtms"].mkdir(parents=True, exist_ok=True)
        data_format.write_numpy_record(root)
        zarr_config.record_storage(config, {"format": "numpy"})

    # Apply CLI overrides to config and write back once, so downstream stages
    # (training, inference) see the correct flags regardless of which
    # combination of --compute-dtms / --no-preprocess the user passed.
    if args.compute_dtms:
        config["preprocessing"]["compute_dtms"] = True
    if args.no_preprocess:
        config["preprocessing"]["skip"] = True
    io.write_json_file(config_path, config)

    # Print preprocessing message and get progress bar.
    print_section_header("Preprocessing dataset")

    if config["preprocessing"]["skip"]:
        progress = progress_bar.get_progress_bar(
            "Converting nifti to Zarr" if zarr_output else "Converting nifti to npy"
        )
    else:
        progress = progress_bar.get_progress_bar("Preprocessing")

    image_columns = config["dataset_info"]["images"]
    crop = config["preprocessing"]["crop_to_foreground"]
    patients = df.to_dict(orient="records")
    prepared_error = None
    if prepared is not None:
        patient, result = prepared
        try:
            _write_preprocessed_result(
                config, str(patient["id"]), result, output_dirs, args.compute_dtms, zarr_output
            )
            patients = [row for row in patients if row["id"] != patient["id"]]
        except Exception as error:
            prepared_error = f"Patient {patient['id']}: {error}"
            patients = [row for row in patients if row["id"] != patient["id"]]
        del result, prepared
    max_workers = getattr(args, "num_workers_preprocess", 1)

    error_messages = [prepared_error] if prepared_error else []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_patient = {
            executor.submit(
                _preprocess_single_patient,
                config,
                patient,
                image_columns,
                fg_bboxes_by_id.get(patient["id"]) if crop else None,
                output_dirs,
                args.compute_dtms,
                zarr_output,
            ): patient
            for patient in patients
        }
        with progress as pb:
            for future in pb.track(
                concurrent.futures.as_completed(future_to_patient),
                total=len(patients),
            ):
                err = future.result()
                if err:
                    error_messages.append(err)

    if error_messages:
        print_warning("\n".join(error_messages))
        print_warning(
            f"{len(error_messages)} of {len(patients)} patient(s) had errors and were skipped."
        )
    else:
        print_success("Preprocessing complete.")
