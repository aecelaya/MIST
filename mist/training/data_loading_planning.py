"""Bounded, isolated calibration of Zarr delivery against actual training work."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from mist.utils import data_format, hardware, zarr_config

PLAN_VERSION = 2
_GIB = 1024**3


def resource_limits() -> dict[str, Any]:
    """Use process affinity and cgroup quotas, rather than node-wide capacity."""
    cpus = float(
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    memory = (
        float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
        if hasattr(os, "sysconf")
        else 8 * _GIB
    )
    root = Path("/sys/fs/cgroup")
    try:
        quota, period = (root / "cpu.max").read_text().split()
        if quota != "max":
            cpus = min(cpus, int(quota) / int(period))
    except (OSError, ValueError):
        try:
            quota = int((root / "cpu/cpu.cfs_quota_us").read_text())
            period = int((root / "cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                cpus = min(cpus, quota / period)
        except (OSError, ValueError):
            pass
    for path in [root / "memory.max", root / "memory/memory.limit_in_bytes"]:
        try:
            value = path.read_text().strip()
            if value != "max":
                memory = min(memory, int(value))
            break
        except (OSError, ValueError):
            pass
    return {"cpus": max(1.0, cpus), "memory_bytes": int(memory)}


def fingerprint(
    config: dict[str, Any], data: data_format.DataLocation, limits: dict[str, Any]
) -> str:
    import torch

    try:
        revision = (
            (Path(data.location) / "zarr.json").stat().st_mtime_ns
            if not data_format.is_url(data.location)
            else None
        )
    except OSError:
        revision = None
    # The hardware is described by the GPU, cuDNN, and the job's CPU and memory
    # limits, not the hostname, so identical cluster nodes share one calibration.
    payload = {
        "store_revision": revision,
        "version": PLAN_VERSION,
        "resources": limits,
        "store": data.location,
        "storage": zarr_config.store_record(data),
        "model": config["model"],
        "spatial": config["spatial_config"],
        "batch": config["training"]["batch_size_per_gpu"],
        "amp": config["training"]["amp"],
        "compile": config["training"].get("compile", False),
        "augmentation": config["training"].get("augmentation"),
        "loss": config["training"]["loss"],
        "optimizer": config["training"]["optimizer"],
        "num_gpus": config["training"]["hardware"].get("num_gpus", 1),
        "runtime": zarr_config.runtime_settings(config),
        "torch": torch.__version__,
        "zarr": data_format.require_zarr().__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def worker_candidates(config: dict[str, Any], limits: dict[str, Any]) -> list[int]:
    from mist.data_loading import augmentation

    training = config["training"]
    world = max(1, training["hardware"].get("num_gpus") or 1)
    settings = zarr_config.runtime_settings(config)
    patch = config["spatial_config"]["patch_size"]
    margin = augmentation.spatial_margin(
        patch, augmentation.settings_from_config(training.get("augmentation", {}))
    )
    window = [n + 2 * m for n, m in zip(patch, margin, strict=True)]
    channels = config["model"]["params"]["in_channels"]
    # Bound prefetched decoded crops to one quarter of the actual RAM quota.
    bytes_per_worker = (
        training["batch_size_per_gpu"]
        * math.prod(window)
        * (4 * channels + 1)
        * settings["prefetch_factor"]
    )
    if config["preprocessing"].get("compute_dtms"):
        bytes_per_worker += (
            training["batch_size_per_gpu"]
            * math.prod(window)
            * 4
            * len(config["dataset_info"]["labels"])
            * settings["prefetch_factor"]
        )
    bytes_per_worker += settings["index_cache_mb"] * 1024**2
    cpu_cap = max(1, math.floor(limits["cpus"] / world) - 2)
    ram_cap = max(1, int(limits["memory_bytes"] * 0.25 / world / max(1, bytes_per_worker)))
    cap = min(cpu_cap, ram_cap)
    requested = settings["planning"]["worker_candidates"]
    return sorted({min(int(n), cap) for n in requested})


def choose_workers(
    rows: list[dict[str, Any]], compute_seconds: float, tolerance: float = 0.05
) -> int:
    """Prefer the least CPU use within tolerance of the best observed training rate."""
    if not rows:
        raise ValueError("No successful loader measurements.")
    best = min(r["pipeline_seconds_per_step"] for r in rows)
    eligible = [
        r
        for r in rows
        if r["pipeline_seconds_per_step"] <= best * (1 + tolerance)
        and r["loader_wait_seconds_per_step"] <= compute_seconds * tolerance
    ]
    if eligible:
        return min(r["workers"] for r in eligible)
    return min(rows, key=lambda r: (r["pipeline_seconds_per_step"], r["workers"]))["workers"]


def resolve_runtime(
    config: dict[str, Any], data: data_format.DataLocation, fold: dict[str, Any]
) -> dict[str, Any] | None:
    """Resolve auto workers without changing explicit counts or stored data."""
    hw = config["training"]["hardware"]
    hw.setdefault("num_cpu_workers", 4)
    previous = config.get("planning", {}).get("data_loading", {})
    automatic = hw["num_cpu_workers"] == "auto" or (
        previous.get("workers_auto", False)
        and hw["num_cpu_workers"] == previous.get("num_cpu_workers")
    )
    if not automatic:
        if previous:
            previous["workers_auto"] = False
            previous["status"] = "explicit"
        return None
    limits = resource_limits()
    world = max(1, hw.get("num_gpus") or 1)
    fallback = min(4, max(1, int(limits["cpus"] / world)))
    if data.format != data_format.ZARR:
        hw["num_cpu_workers"] = fallback
        config.setdefault("planning", {})["data_loading"] = {
            "format": data.format,
            "status": "default",
            "workers_auto": True,
            "num_cpu_workers": fallback,
            "resources": limits,
            "version": PLAN_VERSION,
        }
        return None
    signature = fingerprint(config, data, limits)
    if (
        previous.get("workers_auto")
        and previous.get("fingerprint") == signature
        and previous.get("status") == "measured"
    ):
        hw["num_cpu_workers"] = previous["num_cpu_workers"]
        return previous
    settings = zarr_config.runtime_settings(config)["planning"]
    result = {
        "status": "fallback",
        "workers_auto": True,
        "num_cpu_workers": fallback,
        "fingerprint": signature,
        "resources": limits,
        "version": PLAN_VERSION,
    }
    if hardware.get_accelerator_type() == "cpu":
        result["reason"] = "GPU calibration is unavailable; using bounded CPU defaults."
    else:
        request = {"config": config, "fold": fold, "candidates": worker_candidates(config, limits)}
        print("Planning Zarr loading against GPU training speed...", flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix="mist-loader-plan-") as directory:
                path = Path(directory) / "request.json"
                path.write_text(json.dumps(request))
                process = subprocess.run(
                    [sys.executable, "-m", "mist.training.data_loading_planning", str(path)],
                    stdout=subprocess.PIPE,
                    text=True,
                    check=True,
                    timeout=settings["max_seconds"] + 180,
                )
                measured = json.loads(process.stdout.strip().splitlines()[-1])
            chosen = choose_workers(
                measured["candidates"], measured["compute_seconds_per_step"], settings["tolerance"]
            )
            result.update(measured, status="measured", num_cpu_workers=chosen)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            result["reason"] = (
                f"Calibration could not finish ({type(error).__name__}); using {fallback} workers."
            )
    hw["num_cpu_workers"] = result["num_cpu_workers"]
    config.setdefault("planning", {})["data_loading"] = result
    print(f"Zarr loading: {hw['num_cpu_workers']} workers ({result['status']}).", flush=True)
    return result


def _measure(request: dict[str, Any]) -> dict[str, Any]:
    """Run real training on disposable model/optimizer/RNG state in this process."""
    import numpy as np
    import torch

    import mist.models  # noqa: F401
    from mist.data_loading import augmentation, generic_loader
    from mist.training.trainers.patch_3d_trainer import Patch3DTrainer

    config = request["config"]
    training = config["training"]
    controls = zarr_config.runtime_settings(config)
    options = controls["planning"]
    hardware.tune_gpu_math()
    trainer = object.__new__(Patch3DTrainer)
    trainer.config = config
    trainer.mist_args = argparse.Namespace()
    state = trainer.build_components(rank=0, world_size=1)
    state["model"].train()
    patch = config["spatial_config"]["patch_size"]
    aug_settings = augmentation.settings_from_config(training.get("augmentation", {}))
    margin = augmentation.spatial_margin(patch, aug_settings)
    shape = [n + 2 * m for n, m in zip(patch, margin, strict=True)]
    device = hardware.get_device_for_rank(0)
    batch_size = training["batch_size_per_gpu"]
    classes = len(config["dataset_info"]["labels"])
    resident = {
        "image": torch.randn(
            batch_size, config["model"]["params"]["in_channels"], *shape, device=device
        ),
        "label": torch.randint(classes, (batch_size, 1, *shape), dtype=torch.uint8, device=device),
    }
    if trainer._use_dtms():
        resident["dtm"] = torch.ones(batch_size, classes, *shape, device=device)
    augmenter = augmentation.BatchAugmenter(
        patch_size=patch,
        settings=aug_settings,
        seed=training["seed"],
        normalized_dtms=config["preprocessing"].get("normalize_dtms", True),
    )

    def step(batch):
        loss = trainer.training_step(
            state=state, data=augmenter(batch) if aug_settings.any_enabled else batch
        )
        torch.cuda.synchronize()
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite loss during disposable training calibration.")

    print("Zarr planner: warming the actual training step...", file=sys.stderr, flush=True)
    for _ in range(5):
        step(resident)
    times = []
    for _ in range(10):
        before = time.perf_counter()
        step(resident)
        times.append(time.perf_counter() - before)
    compute = statistics.median(times)
    del resident
    torch.cuda.empty_cache()
    rows = []
    started = time.perf_counter()
    fold = request["fold"]
    timed_steps = min(
        options["timed_batches"], max(32, math.ceil(len(fold["train_images"]) / batch_size))
    )
    trials = [
        (workers, round_index + 1)
        for round_index in range(options["rounds"])
        for workers in (
            request["candidates"] if round_index % 2 == 0 else list(reversed(request["candidates"]))
        )
    ]
    for workers, round_index in trials:
        if rows and time.perf_counter() - started >= options["max_seconds"]:
            break
        print(
            f"Zarr planner: testing {workers} workers (round {round_index})...",
            file=sys.stderr,
            flush=True,
        )
        iterator = None
        try:
            iterator = generic_loader.get_training_dataset(
                image_paths=fold["train_images"],
                label_paths=fold["train_labels"],
                dtm_paths=fold["train_dtms"],
                batch_size=batch_size,
                roi_size=tuple(patch),
                labels=config["dataset_info"]["labels"][1:],
                oversampling=training.get(
                    "foreground_prob", training.get("dali_foreground_prob", 0.6)
                ),
                seed=training["seed"],
                num_workers=workers,
                rank=0,
                world_size=1,
                patch_margin=margin,
                zarr_settings=controls,
                _calibration_seed=training["seed"],
            )
            for _ in range(options["warmup_batches"]):
                iterator.next()
            torch.cuda.synchronize()
            delivery = []
            for _ in range(timed_steps):
                before = time.perf_counter()
                batch = iterator.next()[0]
                torch.cuda.synchronize()
                delivery.append(time.perf_counter() - before)
                del batch
                if time.perf_counter() - started >= options["max_seconds"]:
                    break
            augmenter = augmentation.BatchAugmenter(
                patch_size=patch,
                settings=aug_settings,
                seed=training["seed"],
                normalized_dtms=config["preprocessing"].get("normalize_dtms", True),
            )
            wait = []
            before = time.perf_counter()
            for _ in range(options["pipeline_steps"]):
                begin = time.perf_counter()
                batch = iterator.next()[0]
                wait.append(time.perf_counter() - begin)
                step(batch)
                del batch
            row = {
                "workers": workers,
                "round": round_index,
                "loader_mean_seconds": statistics.mean(delivery),
                "loader_p95_seconds": float(np.percentile(delivery, 95)),
                "timed_batches": len(delivery),
                "pipeline_seconds_per_step": (time.perf_counter() - before)
                / options["pipeline_steps"],
                "loader_wait_seconds_per_step": statistics.mean(wait),
            }
            rows.append(row)
            print(
                f"Zarr planner: {workers} workers, {row['pipeline_seconds_per_step']:.4f} s/step.",
                file=sys.stderr,
                flush=True,
            )
        finally:
            if iterator is not None and iterator._iterator is not None:
                iterator._iterator._shutdown_workers()
    aggregated = []
    for workers in sorted({row["workers"] for row in rows}):
        measured = [row for row in rows if row["workers"] == workers]
        aggregated.append(
            {
                "workers": workers,
                "rounds": len(measured),
                "loader_mean_seconds": statistics.mean(
                    row["loader_mean_seconds"] for row in measured
                ),
                "loader_p95_seconds": max(row["loader_p95_seconds"] for row in measured),
                "pipeline_seconds_per_step": max(
                    row["pipeline_seconds_per_step"] for row in measured
                ),
                "loader_wait_seconds_per_step": max(
                    row["loader_wait_seconds_per_step"] for row in measured
                ),
            }
        )
    return {
        "compute_seconds_per_step": compute,
        "candidates": aggregated,
        "trials": rows,
        "aggregation": "worst observed pipeline time and waiting across reversed repeats",
        "coverage": "complete" if len(rows) == len(trials) else "time budget limited",
        "cache_state": "uncontrolled; warm-up and training-cohort delivery",
        "sampling": "paired calibration crops and augmentation seeds; actual training RNG untouched",
        "measurement": "real augmentation, training loss, backward, optimizer, and GPU synchronization",
    }


if __name__ == "__main__":
    print(json.dumps(_measure(json.loads(Path(sys.argv[1]).read_text()))))
