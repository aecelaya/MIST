"""Utility functions for MIST trainers."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mist.preprocessing import foreground_locations
from mist.utils import data_format, hardware


def _format_parameter_count(num_params: int) -> str:
    """Format a parameter count as e.g. '0.68M (683,412)'."""
    return f"{num_params / 1e6:.2f}M ({num_params:,})"


def training_summary_rows(
    config: dict[str, Any],
    num_params: int,
    world_size: int,
) -> list[tuple[str, str]]:
    """Build (label, value) rows summarizing a training run for display.

    Args:
        config: The resolved MIST configuration.
        num_params: Number of trainable parameters in the model.
        world_size: Number of processes/GPUs participating in training.

    Returns:
        Ordered list of (label, value) rows.
    """
    training = config["training"]
    model_params = config["model"].get("params") or {}
    num_gpus = max(1, world_size)
    per_gpu = training["batch_size_per_gpu"]
    global_batch = per_gpu * num_gpus
    patch_size = " × ".join(str(dim) for dim in config["spatial_config"]["patch_size"])
    compile_requested = training.get("compile", False)
    rows: list[tuple[str, str]] = [
        ("Model", str(config["model"]["architecture"])),
        ("Parameters", _format_parameter_count(num_params)),
    ]
    spatial_order = model_params.get("network_spatial_order", "xyz")
    if spatial_order != "xyz":
        rows.append(("Spatial order", str(spatial_order)))
    if model_params.get("use_deep_supervision") is False:
        rows.append(("Deep supervision", "off"))
    rows.extend(
        [
            ("AMP", _precision_name(training["amp"])),
            (
                "torch.compile",
                "on" if hardware.resolve_compile(compile_requested) else "off",
            ),
            ("GPUs", str(num_gpus)),
            ("Global batch size", f"{global_batch} ({per_gpu}/GPU × {num_gpus})"),
            ("Patch size", patch_size),
            ("Epochs", str(training["epochs"])),
            ("Saved model", _saved_model_description(training)),
        ]
    )
    return rows


def _precision_name(amp: bool | str) -> str:
    """Describe a resolved training.amp setting."""
    if amp == hardware.FP16:
        return "FP16"
    return "BF16" if amp else "off (FP32)"


def _saved_model_description(training: dict[str, Any]) -> str:
    """Describe which model is saved for inference and how often validation runs."""
    validate_every = training.get("validate_every", 1)
    every = "every epoch" if validate_every == 1 else f"every {validate_every} epochs"
    if training.get("val_percent", 0.0) > 0.0:
        return (
            f"best smoothed validation loss ({training['val_percent'] * 100:g}% "
            f"of training cases, validated {every})"
        )
    cap = training.get("max_val_cases")
    cases = "held-out fold" if cap is None else f"up to {cap} held-out cases"
    return f"final epoch ({cases} validated {every})"


class RunningMean:
    """Simple moving average for loss tracking.

    This class tracks the mean of a series of values (e.g., loss values) over
    time. It is reset after each epoch.

    Attributes:
        count: Number of values added.
        total: Sum of values added.
    """

    def __init__(self):
        self.count = 0
        self.total = 0

    def __call__(self, loss: float) -> float:
        """Update the mean with a new loss value."""
        self.total += loss
        self.count += 1
        return self.result()

    def result(self) -> float:
        """Return the current mean."""
        return self.total / self.count if self.count != 0 else 0.0

    def reset_states(self):
        """Reset the mean tracker."""
        self.count = 0
        self.total = 0


def sanity_check_fold_data(
    fold: int,
    train_images: Sequence[str | Path],
    train_labels: Sequence[str | Path],
    val_images: Sequence[str | Path],
    val_labels: Sequence[str | Path],
    train_dtms: Sequence[str | Path],
) -> None:
    """Sanity check the fold data for training and validation.

    Ensures:
      - Non-empty train/val sets.
      - 1:1 pairing (counts) within train and within val.
      - No duplicates within each set.
      - No train/val leakage (images and labels).
      - If train_dtms is provided, they exist, match train count, have no
        duplicates, and their file stems align with train_images.
      - Filenames (stems) align across modalities (img/label and optionally DTM).

    Args:
        fold: The fold number being checked.
        train_images: List of training image paths.
        train_labels: List of training label paths.
        val_images: List of validation image paths.
        val_labels: List of validation label paths.
        train_dtms: List of training DTM paths, or None if not using DTMs.

    Raises:
        ValueError: If any of the checks fail, providing details on the issue.
    """

    def _normalize(paths: Sequence[str | Path]) -> list[str]:
        return [str(Path(p).expanduser().resolve()) for p in paths]

    # Normalize everything to absolute string paths
    tr_img = _normalize(train_images)
    tr_lbl = _normalize(train_labels)
    va_img = _normalize(val_images)
    va_lbl = _normalize(val_labels)
    tr_dtm = _normalize(train_dtms) if train_dtms is not None else None

    n_tr_img, n_tr_lbl = len(tr_img), len(tr_lbl)
    n_va_img, n_va_lbl = len(va_img), len(va_lbl)

    # Non-empty sets.
    if min(n_tr_img, n_tr_lbl, n_va_img, n_va_lbl) == 0:
        raise ValueError(
            f"Fold {fold} has empty data after split. "
            f"counts: train_images={n_tr_img}, train_labels={n_tr_lbl}, "
            f"val_images={n_va_img}, val_labels={n_va_lbl}"
        )

    # 1:1 pairing within train and within val.
    if n_tr_img != n_tr_lbl:
        raise ValueError(
            f"Fold {fold} mismatch: train_images ({n_tr_img}) != train_labels ({n_tr_lbl})"
        )
    if n_va_img != n_va_lbl:
        raise ValueError(
            f"Fold {fold} mismatch: val_images ({n_va_img}) != val_labels ({n_va_lbl})"
        )

    # No duplicates inside each split.
    if len(set(tr_img)) != n_tr_img:
        raise ValueError(f"Fold {fold} has duplicate entries in train_images.")
    if len(set(tr_lbl)) != n_tr_lbl:
        raise ValueError(f"Fold {fold} has duplicate entries in train_labels.")
    if len(set(va_img)) != n_va_img:
        raise ValueError(f"Fold {fold} has duplicate entries in val_images.")
    if len(set(va_lbl)) != n_va_lbl:
        raise ValueError(f"Fold {fold} has duplicate entries in val_labels.")

    # No train/val overlap (data leakage) — check both images and labels.
    overlap_img = set(tr_img) & set(va_img)
    overlap_lbl = set(tr_lbl) & set(va_lbl)
    if overlap_img:
        example = next(iter(overlap_img))
        raise ValueError(
            f"Fold {fold} train/val overlap in images ({len(overlap_img)} files), e.g.: {example}"
        )
    if overlap_lbl:
        example = next(iter(overlap_lbl))
        raise ValueError(
            f"Fold {fold} train/val overlap in labels ({len(overlap_lbl)} files), e.g.: {example}"
        )

    # Optional: ensure file stems (patient ids) align within each split.
    def _stems(paths: Sequence[str]) -> list[str]:
        return [data_format.case_id(p) for p in paths]

    if _stems(tr_img) != _stems(tr_lbl):
        raise ValueError(f"Fold {fold} image/label stem mismatch in training set.")
    if _stems(va_img) != _stems(va_lbl):
        raise ValueError(f"Fold {fold} image/label stem mismatch in validation set.")

    # If DTMs are provided, ensure they align with training images.
    if tr_dtm is not None:
        if len(tr_dtm) != n_tr_img:
            raise ValueError(
                f"Fold {fold} mismatch: train_dtms ({len(tr_dtm)}) != train_images ({n_tr_img})"
            )
        if len(set(tr_dtm)) != len(tr_dtm):
            raise ValueError(f"Fold {fold} has duplicate entries in DTMs.")
        if _stems(tr_img) != _stems(tr_dtm):
            raise ValueError(f"Fold {fold} image/DTM stem mismatch in training set.")


def get_npy_paths(
    data_dir: str | Path,
    patient_ids: Sequence[str | Path],
    *,
    suffix: str = ".npy",
    must_exist: bool = True,
) -> list[str]:
    """Get paths to .npy files for given patient IDs.

    Args:
        data_dir: Directory containing the .npy files.
        patient_ids: List of patient IDs to construct file paths.
        suffix: File suffix to append to each patient ID (default: ".npy").
        must_exist: If True, raise FileNotFoundError if any expected file is
            missing.

    Returns:
        List of absolute paths to the .npy files for the given patient IDs.

    Raises:
        FileNotFoundError: If must_exist is True and any expected file does not
            exist.
    """
    base = Path(data_dir).expanduser().resolve()
    paths = [str((base / f"{pid}{suffix}").resolve()) for pid in patient_ids]
    if must_exist:
        missing = [p for p in paths if not Path(p).exists()]
        if missing:
            preview = ", ".join(missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise FileNotFoundError(
                f"Missing {len(missing)} expected files under {base}: {preview}{more}"
            )
    return paths


def get_data_paths(
    data: data_format.DataLocation,
    array: str,
    patient_ids: Sequence[str | Path],
    *,
    must_exist: bool = True,
) -> list[str]:
    """Get the paths the data loader reads one kind of array from, per patient.

    Args:
        data: The preprocessed data, from data_format.from_args.
        array: data_format.IMAGE, LABEL, or DTM.
        patient_ids: The patients, in the order to return their paths.
        must_exist: If True, raise FileNotFoundError if any array is missing.

    Returns:
        Absolute .npy paths for NumPy data, or ``<store>/<id>/<array>`` paths
        for a Zarr store.

    Raises:
        FileNotFoundError: If must_exist is True and any array is missing.
    """
    if data.format == data_format.NUMPY:
        data_dir = Path(data.location) / data_format.NUMPY_FOLDERS[array]
        if must_exist:
            return get_npy_paths(data_dir=data_dir, patient_ids=patient_ids)
        return get_npy_paths(data_dir=data_dir, patient_ids=patient_ids, must_exist=False)

    ids = [str(pid) for pid in patient_ids]
    paths = [data_format.zarr_array_path(data.location, pid, array) for pid in ids]
    if must_exist and ids:
        stored = data_format.zarr_case_arrays(data.location)
        missing = [
            path for pid, path in zip(ids, paths, strict=True) if f"{pid}/{array}" not in stored
        ]
        if missing:
            preview = ", ".join(missing[:5])
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise FileNotFoundError(
                f"Missing {len(missing)} expected arrays in {data.location}: {preview}{more}"
            )
    return paths


def preprocessed_data_problems(numpy_dir: Path) -> list[str]:
    """Find signs that the data was preprocessed by MIST 2.x.

    Checks one label file, since mist_preprocess saves them all the same way.

    Args:
        numpy_dir: The folder mist_preprocess wrote to.

    Returns:
        Sentences describing each problem found, to print as warnings.
    """
    labels = sorted((numpy_dir / "labels").glob("*.npy"))
    if not labels:
        return []
    problems = []
    label = np.load(labels[0], mmap_mode="r")
    if label.flags.f_contiguous and not label.flags.c_contiguous:
        problems.append(
            "Labels are saved in Fortran order, so the data loader can't read "
            "patches with positioned reads, which is slower on network "
            "filesystems. Run mist_preprocess again to fix this."
        )
    if not (numpy_dir / foreground_locations.FOLDER).is_dir():
        problems.append(
            "There are no saved foreground locations, so the generic loader scans "
            "each label in each worker. Run mist_preprocess again to save them."
        )
    return problems
