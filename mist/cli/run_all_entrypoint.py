"""Run analyze, preprocess, and train in one command."""

import argparse
from argparse import ArgumentDefaultsHelpFormatter

# MIST imports.
from mist.cli import args as argmod
from mist.cli.analyze_entrypoint import analyze_entry
from mist.cli.preprocess_entrypoint import preprocess_entry
from mist.cli.train_entrypoint import train_entry

# Boolean flags whose default is True, so False has to be passed explicitly.
_TRUE_BY_DEFAULT = {"zarr_shards"}


def _ns_to_argv(ns: argparse.Namespace, keys: list[str]) -> list[str]:
    """Convert a subset of Namespace fields into an argv list."""
    argv: list[str] = []
    for k in keys:
        if not hasattr(ns, k):
            continue
        v = getattr(ns, k)
        if v is None:
            continue
        flag = f"--{k.replace('_', '-')}"
        if isinstance(v, bool):
            if v:
                argv.append(flag)
            elif k in _TRUE_BY_DEFAULT:
                argv.extend([flag, "false"])
        elif isinstance(v, (list, tuple)):
            if len(v) == 0:
                continue
            argv.append(flag)
            argv.extend(str(x) for x in v)
        else:
            argv.extend([flag, str(v)])
    return argv


def _parse_run_all_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build and parse args for the run-all entrypoint."""
    parser = argmod.ArgParser(
        prog="mist_run_all",
        description="Run Analyzer → Preprocess → Train in one go.",
        conflict_handler="resolve",  # critical: resolve duplicates
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    # Add all stage args directly into this parser (no parents).
    argmod.add_analyzer_args(parser)
    argmod.add_preprocess_args(parser)
    argmod.add_train_args(parser)

    ns = parser.parse_args(argv)

    if getattr(ns, "resume", False):
        # mist_run_all reruns analyze, which stops on an existing config.json
        # unless --overwrite is given, and --overwrite conflicts with --resume.
        parser.error(
            "--resume is not supported by mist_run_all. Use mist_train "
            "--resume to continue an interrupted training run."
        )
    return ns


def run_all_entry(argv: list[str] | None = None) -> None:
    """Entrypoint for running analyze, preprocess, and train sequentially."""
    ns = _parse_run_all_args(argv)

    analyzer_keys = [
        "data",
        "results",
        "nfolds",
        "num_workers_analyze",
        "verify",
        "overwrite",
    ]
    preprocess_keys = [
        "results",
        "numpy",
        "zarr",
        "zarr_chunks",
        "zarr_shards",
        "num_workers_preprocess",
        "no_preprocess",
        "compute_dtms",
        "overwrite",
    ]
    train_keys = [
        "results",
        "numpy",
        "zarr",
        "model",
        "patch_size",
        "loss",
        "composite_loss_weighting",
        "epochs",
        "warmup_epochs",
        "batch_size_per_gpu",
        "learning_rate",
        "lr_scheduler",
        "optimizer",
        "l2_penalty",
        "folds",
        "num_workers_evaluate",
        "num_cpu_workers",
        "val_percent",
        "validate_every",
        "max_val_cases",
        "pretrained_weights",
        "pretrained_config",
        "input_channel_strategy",
        "overwrite",
    ]

    # Run each stage with the appropriate subset of args.
    analyze_entry(_ns_to_argv(ns, analyzer_keys))
    preprocess_entry(_ns_to_argv(ns, preprocess_keys))
    train_entry(_ns_to_argv(ns, train_keys))


if __name__ == "__main__":
    run_all_entry()  # pragma: no cover
