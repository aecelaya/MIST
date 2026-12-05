"""Entrypoint for the preprocessing pipeline."""

import argparse
from argparse import ArgumentDefaultsHelpFormatter
from pathlib import Path

# MIST imports.
from mist.cli import args as argmod
from mist.preprocessing import preprocess
from mist.utils import data_format
from mist.utils.console import print_warning


def _parse_preprocess_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI for the preprocessing pipeline."""
    parser = argmod.ArgParser(
        formatter_class=ArgumentDefaultsHelpFormatter,
        description="Preprocess a dataset into NumPy files or a Zarr store for MIST.",
    )
    # Add preprocessing-specific args.
    argmod.add_preprocess_args(parser)

    ns = parser.parse_args(argv)
    if getattr(ns, "zarr_chunks", None) and not getattr(ns, "zarr", None):
        parser.error("--zarr-chunks only applies with --zarr.")
    if getattr(ns, "zarr_shards", True) is False and not getattr(ns, "zarr", None):
        parser.error("--zarr-shards only applies with --zarr.")
    return ns


def _ensure_analyze_artifacts(ns: argparse.Namespace) -> Path:
    """Verify the results dir exists and has analyzer outputs."""
    results_dir = Path(ns.results).expanduser().resolve()
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory does not exist: {results_dir}")

    required = ["config.json", "train_paths.csv", "fg_bboxes.csv"]
    missing = [f for f in required if not (results_dir / f).is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required file(s) produced by analyze: "
            + ", ".join(missing)
            + f" (in {results_dir})"
        )
    return results_dir


def _prepare_preprocess_dirs(ns: argparse.Namespace) -> None:
    """Check the destination for preprocessed data, and create it if it's local.

    A destination that already holds data needs --overwrite. With --zarr, the
    store itself is created (replacing what's there) by preprocess_dataset.
    """
    data = data_format.from_args(ns)
    overwrite = getattr(ns, "overwrite", False)
    if data.format == data_format.ZARR:
        data_format.require_zarr()
    if data.format == data_format.ZARR and data_format.is_url(data.location):
        if data_format.zarr_store_exists(data.location):
            if not overwrite:
                raise FileExistsError(
                    f"Destination {data.location} already holds a Zarr store. "
                    "Use --overwrite or choose a different --zarr store."
                )
            print_warning(f"Overwriting existing preprocessed data in {data.location}")
        return

    destination = Path(data.location)

    # If the target exists and is non-empty, require --overwrite.
    if destination.exists():
        # Consider “non-empty” to be having any file/dir inside.
        non_empty = any(destination.iterdir())
        if non_empty and not overwrite:
            raise FileExistsError(
                f"Destination {destination} already contains files. "
                f"Use --overwrite or choose a different {data.flag} "
                + ("directory." if data.format == data_format.NUMPY else "store.")
            )
        if non_empty and overwrite:
            print_warning(f"Overwriting existing preprocessed data in {destination}")

    destination.mkdir(parents=True, exist_ok=True)


def preprocess_entry(argv: list[str] | None = None) -> None:
    """Entrypoint for the preprocess command."""
    ns = _parse_preprocess_args(argv)
    _ensure_analyze_artifacts(ns)
    _prepare_preprocess_dirs(ns)
    preprocess.preprocess_dataset(ns)


if __name__ == "__main__":
    preprocess_entry()  # pragma: no cover
