"""Handle command line arguments for main MIST pipelines."""

import argparse
from argparse import ArgumentParser

from mist.loss_functions.alpha_schedulers import list_alpha_schedulers
from mist.loss_functions.loss_registry import list_registered_losses

# MIST imports.
from mist.models.model_registry import list_registered_models
from mist.training.lr_schedulers.lr_scheduler_registry import list_lr_schedulers
from mist.training.optimizers.optimizer_registry import list_optimizers


def positive_int(value: str | int) -> int:
    """Check if the input is a positive integer."""
    integer_value = int(value)
    if integer_value <= 0:
        raise argparse.ArgumentTypeError(
            f"Argparse error. Expected a positive integer but got {value}."
        )
    return integer_value


def worker_count(value: str | int) -> str | int:
    """An explicit worker count, or automatic Zarr calibration."""
    return "auto" if value == "auto" else non_negative_int(value)


def positive_float(value: str | float) -> float:
    """Check if the input is a positive float."""
    float_value = float(value)
    if float_value <= 0:
        raise argparse.ArgumentTypeError(
            f"Argparse error. Expected a positive float but got {value}."
        )
    return float_value


def non_negative_int(value: str | int) -> int:
    """Check if the input is a non-negative integer."""
    integer_value = int(value)
    if integer_value < 0:
        raise argparse.ArgumentTypeError(
            f"Argparse error. Expected a non-negative integer but got {value}."
        )
    return integer_value


def float_0_1(value: str | float) -> float:
    """Check if the input is a float in [0, 1]."""
    float_value = float(value)
    if not 0 <= float_value <= 1:
        raise argparse.ArgumentTypeError(
            f"Argparse error. Expected a float from range [0, 1], but got {value}."
        )
    return float_value


def str2bool(value: str | bool) -> bool:
    """Convert a string to a boolean value."""
    if isinstance(value, bool):
        return value
    v = value.lower()
    if v in ("yes", "true", "t", "y", "1"):
        return True
    if v in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected!")


class ArgParser(ArgumentParser):
    """Argument parser for MIST pipelines."""

    def arg(self, *args, **kwargs):
        """Add an argument to the parser."""
        return super().add_argument(*args, **kwargs)

    def flag(self, *args, **kwargs):
        """Add a flag to the parser (store_true)."""
        return super().add_argument(*args, action="store_true", **kwargs)

    def boolean_flag(self, *args, **kwargs):
        """Add a boolean flag with optional explicit true/false."""
        return super().add_argument(
            *args,
            type=str2bool,
            nargs="?",
            const=True,
            metavar="BOOLEAN",
            **kwargs,
        )


def add_data_format_args(parser: ArgParser) -> None:
    """Add --numpy and --zarr, a required pair of which exactly one is passed.

    Safe to call more than once on one parser (mist_run_all adds the preprocess
    and train arguments to the same parser): later calls do nothing.
    """
    if "--numpy" in parser._option_string_actions:
        return
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--numpy",
        type=str,
        help="Folder of preprocessed NumPy data: one .npy file per case and array.",
    )
    g.add_argument(
        "--zarr",
        type=str,
        help=(
            "Zarr store of preprocessed data, chunked for patch reads: a local path "
            'or a URL such as s3:// or gs://. Needs `pip install "mist-medical[zarr]"`.'
        ),
    )


def add_analyzer_args(parser: ArgParser) -> None:
    """Add arguments for the Analyzer class."""
    g = parser.add_argument_group("Analyzer")
    g.add_argument("--data", type=str, required=True, help="Path to dataset JSON file.")
    g.add_argument("--results", type=str, required=True, help="Path to output of MIST pipeline.")
    g.add_argument("--nfolds", type=int, help="Number of cross-validation folds.")
    g.add_argument(
        "--num-workers-analyze",
        type=positive_int,
        default=1,
        help="Number of parallel workers for dataset analysis.",
    )
    parser.flag(
        "--verify",
        help=("Verify dataset integrity before analysis (checks headers, dimensions, etc.)."),
    )
    parser.boolean_flag(
        "--overwrite",
        default=False,
        help="Overwrite previous configuration/results.",
    )


def add_preprocess_args(parser: ArgParser) -> None:
    """Add arguments for the preprocessing pipeline."""
    g = parser.add_argument_group("Preprocess")
    g.add_argument("--results", type=str, required=True, help="Path to output of MIST pipeline.")
    add_data_format_args(parser)
    g.add_argument(
        "--zarr-chunks",
        nargs=3,
        type=positive_int,
        metavar=("X", "Y", "Z"),
        help=("Override the automatically planned Zarr chunk shape with X Y Z. Only with --zarr."),
    )
    parser.boolean_flag(
        "--zarr-shards",
        default=None,
        help=(
            "Store each Zarr array as one shard file holding all its chunks, so a "
            "case is a few files rather than hundreds. Pass false to store one "
            "file per chunk. Only with --zarr."
        ),
    )
    g.add_argument(
        "--num-workers-preprocess",
        type=positive_int,
        default=1,
        help="Number of parallel workers for preprocessing.",
    )
    parser.boolean_flag(
        "--no-preprocess",
        default=False,
        help=(
            "Skip all preprocessing steps (reorientation, cropping, "
            "resampling, normalization) and only convert raw NIfTI files "
            "into NumPy format. Use when images are already fully "
            "preprocessed externally. DTMs are still computed if "
            "--compute-dtms is also passed."
        ),
    )
    parser.boolean_flag(
        "--compute-dtms",
        default=False,
        help=(
            "Compute per-class Distance Transform Maps (DTMs) from ground "
            "truth masks. DTMs encode each voxel's signed distance to the "
            "nearest label boundary and are required by certain loss "
            "functions (bl, hdos, dwce)."
        ),
    )
    parser.boolean_flag(
        "--overwrite",
        default=False,
        help="Overwrite previous configuration/results.",
    )


def add_train_args(parser: ArgParser) -> None:
    """Add arguments for the training pipeline."""
    g = parser.add_argument_group("Train")
    # Input data.
    g.add_argument("--results", type=str, required=True, help="Path to output of MIST pipeline.")
    add_data_format_args(parser)

    # Model.
    g.add_argument(
        "--model",
        type=str,
        choices=list_registered_models(),
        help="Network architecture.",
    )
    g.add_argument(
        "--patch-size",
        nargs=3,
        type=positive_int,
        metavar=("X", "Y", "Z"),
        help="Patch size as three ints: X Y Z.",
    )

    # Loss function.
    g.add_argument(
        "--loss",
        type=str,
        choices=list_registered_losses(),
        help="Loss function for training.",
    )
    g.add_argument(
        "--composite-loss-weighting",
        type=str,
        choices=list_alpha_schedulers(),
        help="Weighting schedule for composite losses.",
    )

    # Training loop.
    g.add_argument("--epochs", type=non_negative_int, help="Number of epochs per fold.")
    g.add_argument(
        "--batch-size-per-gpu",
        type=positive_int,
        help="Batch size per GPU/CPU worker.",
    )
    g.add_argument(
        "--learning-rate",
        type=positive_float,
        default=None,
        help="Learning rate.",
    )
    g.add_argument(
        "--lr-scheduler",
        type=str,
        choices=list_lr_schedulers(),
        help="Learning rate scheduler.",
    )
    g.add_argument(
        "--warmup-epochs",
        type=non_negative_int,
        default=None,
        help="Number of linear warmup epochs before the main LR schedule.",
    )
    g.add_argument(
        "--optimizer",
        type=str,
        choices=list_optimizers(),
        help="Optimizer to use.",
    )
    g.add_argument(
        "--l2-penalty",
        type=positive_float,
        help="L2 penalty (weight decay).",
    )
    g.add_argument("--folds", nargs="+", type=int, help="Specify which folds to run.")
    g.add_argument(
        "--num-cpu-workers",
        type=worker_count,
        default=None,
        help="DataLoader workers per GPU, or auto to calibrate Zarr loading.",
    )
    g.add_argument(
        "--val-percent",
        type=float_0_1,
        help=(
            "Percent of the training set to hold out for validation (0.0-1.0). "
            "If above 0, the model with the lowest smoothed validation loss is "
            "saved; otherwise the final-epoch model is saved."
        ),
    )
    g.add_argument(
        "--validate-every",
        type=positive_int,
        help=(
            "Run validation every N epochs. With a validation split (--val-percent "
            "above 0) it also runs on the last epoch."
        ),
    )
    g.add_argument(
        "--max-val-cases",
        type=positive_int,
        help=(
            "Without a validation split (--val-percent 0), validate on at most N "
            "held-out cases, the same ones each time."
        ),
    )
    g.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume training from the latest checkpoint.",
    )

    # Evaluation workers.
    g.add_argument(
        "--num-workers-evaluate",
        type=positive_int,
        default=1,
        help="Number of parallel workers for post-training evaluation.",
    )

    # Transfer learning.
    g.add_argument(
        "--pretrained-weights",
        type=str,
        default=None,
        help="Path to pretrained checkpoint to initialize the encoder from. "
        "Accepts a single fold checkpoint or the output of mist_average_weights.",
    )
    g.add_argument(
        "--pretrained-config",
        type=str,
        default=None,
        help="Path to the source model's config.json for encoder compatibility "
        "validation. Strongly recommended with --pretrained-weights; if "
        "omitted, MIST warns and skips the compatibility check (weights still "
        "load - incompatible tensors are skipped).",
    )
    g.add_argument(
        "--input-channel-strategy",
        type=str,
        default="average",
        choices=["average", "first", "skip"],
        help="How to handle in_channels mismatch between source and target "
        "encoder. 'average': mean over source channels. 'first': use "
        "first source channel only. 'skip': keep random init.",
    )

    # Overwrite.
    parser.boolean_flag(
        "--overwrite",
        default=False,
        help="Overwrite previous configuration/results.",
    )
