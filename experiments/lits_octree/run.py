"""Run normal MIST training and explicit single-fold evaluation, or smoke checks."""

import argparse
import copy
import json
import shutil
import statistics
import time
from pathlib import Path

import pandas as pd
import torch

from mist.cli.evaluation_entrypoint import evaluation_entry
from mist.cli.train_entrypoint import _create_train_dirs, _parse_train_args, train_entry
from mist.inference.inferers.sliding_window import predict_with_fallback
from mist.models.model_loader import load_model_from_config
from mist.training.trainers.patch_3d_trainer import Patch3DTrainer
from mist.utils import hardware


def smoke(results, store):
    """Use fresh output; never change the full-run configuration."""
    smoke_dir = results / "smoke"
    smoke_dir.mkdir(exist_ok=False)
    cfg = json.loads((results / "config.json").read_text())
    cfg = copy.deepcopy(cfg)
    cfg["training"].update(epochs=1, min_steps_per_epoch=3, validate_every=25, warmup_epochs=0)
    cfg["training"]["hardware"]["num_cpu_workers"] = 2
    (smoke_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for name in ("train_paths.csv", "fg_bboxes.csv"):
        shutil.copy2(results / name, smoke_dir / name)
    ns = _parse_train_args(["--results", str(smoke_dir), "--zarr", str(store), "--folds", "0"])
    _create_train_dirs(smoke_dir, False)
    print("GPU:", torch.cuda.get_device_name(), "torch:", torch.__version__, flush=True)
    started = time.perf_counter()
    trainer = Patch3DTrainer(ns)
    step_times = []
    training_step = trainer.training_step

    def timed_step(**kwargs):
        torch.cuda.synchronize()
        before = time.perf_counter()
        loss = training_step(**kwargs)
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - before)
        return loss

    trainer.training_step = timed_step
    # This smoke intentionally uses three updates rather than the normal
    # dataset-derived epoch length. Full training uses unmodified trainer.fit.
    trainer.folds[0]["steps_per_epoch"] = 3
    trainer.fit()
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_reserved() / 1024**3
    model = load_model_from_config(str(smoke_dir / "models/fold_0.pt"), cfg).cuda().eval()
    with torch.inference_mode(), hardware.autocast_context(True):
        sample = torch.randn(1, 1, 144, 128, 128, device="cuda")
        before = time.perf_counter()
        prediction = predict_with_fallback(
            inputs=sample,
            roi_size=[128] * 3,
            overlap=0.5,
            sw_batch_size=1,
            predictor=model,
            device=sample.device,
        )
        torch.cuda.synchronize()
        assert prediction.shape == (1, 3, 144, 128, 128) and torch.isfinite(prediction).all()
        inference_seconds = time.perf_counter() - before
    stats = {
        "training_step_seconds": step_times,
        "median_warm_step_seconds": statistics.median(step_times[1:]),
        "train_wall_seconds": train_seconds,
        "peak_reserved_gib": peak,
        "two_window_inference_seconds": inference_seconds,
        "last_mesh": model.last_stats,
    }
    (smoke_dir / "smoke_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("SMOKE_PASS", json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.results, args.zarr)
        return
    train_entry(["--results", str(args.results), "--zarr", str(args.zarr), "--folds", "0"])
    rows = pd.read_csv(args.results / "train_paths.csv")
    rows = rows.loc[rows["fold"] == 0, ["id", "mask"]].copy()
    rows["prediction"] = [
        str(args.results / "predictions/train/raw" / f"{patient}.nii.gz") for patient in rows["id"]
    ]
    missing = [p for p in rows["prediction"] if not Path(p).is_file()]
    if missing:
        raise RuntimeError(f"Missing fold-0 predictions: {missing}")
    csv_path = args.results / "fold_0_paths.csv"
    rows.to_csv(csv_path, index=False)
    evaluation_entry(
        [
            "--config",
            str(args.results / "config.json"),
            "--paths-csv",
            str(csv_path),
            "--output-csv",
            str(args.results / "fold_0_results.csv"),
            "--num-workers-evaluate",
            "4",
        ]
    )
    (args.results / "JOB_COMPLETE").write_text(
        "Full training, held-out inference and MIST evaluation finished.\n"
    )


if __name__ == "__main__":
    main()
