"""Choose a Zarr chunk layout using bounded crops of a preprocessed case."""

import math
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from mist.data_loading import array_sources, augmentation
from mist.utils import data_format, zarr_config

PLAN_VERSION = 1


def read_window(config: dict[str, Any]) -> list[int]:
    median = config["preprocessing"].get("median_resampled_image_size") or [128] * 3
    patch = config["spatial_config"].get("patch_size", "auto")
    if patch == "auto":
        patch = [min(128, int(n)) for n in median]
    margin = augmentation.spatial_margin(
        patch, augmentation.settings_from_config(config.get("training", {}).get("augmentation", {}))
    )
    return [int(n) + 2 * m for n, m in zip(patch, margin, strict=True)]


def candidate_chunks(config: dict[str, Any], shape: tuple[int, ...]) -> list[list[int]]:
    """Evaluate powers of two, clipping small axes and bounding decoded chunks."""
    channels = shape[3] if len(shape) > 3 else 1
    median = config.get("preprocessing", {}).get("median_resampled_image_size") or shape[:3]
    candidates = []
    for edge in [32, 64, 128, 256]:
        chunk = [min(edge, int(n)) for n in median]
        if math.prod(chunk) * channels * 4 <= 64 * 1024**2 and chunk not in candidates:
            candidates.append(chunk)
    return candidates


def read_amplification(chunks: list[int], window: list[int], median: list[int]) -> float:
    """Estimate decoded/requested voxels, including chunk alignment and padding."""
    factor = 1.0
    for chunk, wanted, dimension in zip(chunks, window, median, strict=True):
        dimension = max(1, int(dimension))
        chunk = min(chunk, dimension)
        wanted = min(wanted, dimension)
        last_start = dimension - wanted
        counts = [
            ((start + wanted - 1) // chunk - start // chunk + 1)
            for start in [i * last_start // 31 for i in range(32)]
        ]
        factor *= sum(counts) / len(counts) * chunk / wanted
    return factor


def choose_chunks(
    rows: list[dict[str, Any]], window: list[int], median: list[int], tolerance: float = 0.25
) -> list[int]:
    """Avoid large overreads when a smaller layout delivers nearly the same speed."""
    best = min(row["seconds_per_crop"] for row in rows)
    for row in rows:
        row["estimated_read_amplification"] = read_amplification(row["chunks"], window, median)
    eligible = [row for row in rows if row["seconds_per_crop"] <= best * (1 + tolerance)]
    return min(
        eligible, key=lambda row: (row["estimated_read_amplification"], row["seconds_per_crop"])
    )["chunks"]


def sample_arrays(
    arrays: dict[str, np.ndarray], window: list[int], max_bytes: int
) -> dict[str, np.ndarray]:
    shape = arrays[data_format.IMAGE].shape[:3]
    tile = [min(int(n), max(2 * w, 64)) for n, w in zip(shape, window, strict=True)]
    bytes_per_voxel = sum(a.dtype.itemsize * math.prod(a.shape[3:]) for a in arrays.values())
    scale = min(1.0, (max_bytes / max(1, math.prod(tile) * bytes_per_voxel)) ** (1 / 3))
    tile = [max(1, int(n * scale)) for n in tile]
    while math.prod(tile) * bytes_per_voxel > max_bytes:
        axis = max(range(3), key=lambda i: tile[i])
        tile[axis] -= 1
    starts = [(int(n) - t) // 2 for n, t in zip(shape, tile, strict=True)]
    slices = tuple(slice(s, s + n) for s, n in zip(starts, tile, strict=True))
    return {name: np.array(array[slices], order="C") for name, array in arrays.items()}


def _measure_layout(
    path: Path,
    arrays: dict[str, np.ndarray],
    chunks: list[int],
    settings: dict[str, Any],
    window: list[int],
    trials: int,
) -> float:
    record = data_format.zarr_record(chunks, "storage_probe", settings["shards"], settings["codec"])
    data_format.create_zarr_store(str(path), record)
    data_format.write_zarr_case(
        str(path), "sample", arrays, chunks, {}, [], shards=settings["shards"]
    )
    opened = [array_sources.open_array(str(path / "sample" / name)) for name in arrays]
    shape = arrays[data_format.IMAGE].shape[:3]
    read = [min(int(n), w) for n, w in zip(shape, window, strict=True)]
    rng = np.random.default_rng(42)
    selections = []
    for _ in range(trials + 1):
        starts = [int(rng.integers(0, int(n) - w + 1)) for n, w in zip(shape, read, strict=True)]
        selections.append(tuple(slice(s, s + w) for s, w in zip(starts, read, strict=True)))
    array_sources.read_case_patch(opened, selections[0])
    times = []
    for selection in selections[1:]:
        before = time.perf_counter()
        patches = array_sources.read_case_patch(opened, selection)
        times.append(time.perf_counter() - before)
        if not times[:-1]:
            for actual, expected in zip(patches, arrays.values(), strict=True):
                np.testing.assert_array_equal(actual, expected[selection])
    return float(np.median(times))


def plan_storage(
    config: dict[str, Any],
    data: data_format.DataLocation,
    arrays: dict[str, np.ndarray],
    settings: dict[str, Any],
) -> tuple[list[int], dict[str, Any]]:
    """Compare native crop reads on the destination filesystem, without full stores."""
    options = settings["planning"]
    window = read_window(config)
    sample = sample_arrays(arrays, window, options["sample_mb"] * 1024**2)
    shape = sample[data_format.IMAGE].shape
    largest_channels = max(math.prod(array.shape[3:]) for array in sample.values())
    candidates = candidate_chunks(config, (*shape[:3], largest_channels))
    # Put the demonstrated conservative layout first when the time budget is tight.
    candidates.sort(
        key=lambda c: (sum(abs(n - min(64, int(s))) for n, s in zip(c, shape, strict=False)), c)
    )
    plan = {
        "version": PLAN_VERSION,
        "method": "sampled_native_crop_reads",
        "read_window": window,
        "sample_shape": list(shape),
        "sample_bytes": sum(a.nbytes for a in sample.values()),
        "candidates": [],
        "cache_state": "uncontrolled, one warm-up per candidate",
        "codec": settings["codec"],
        "shards": settings["shards"],
    }
    if data_format.is_url(data.location):
        chunks, _ = data_format.chunk_shape(config)
        plan.update(
            status="fallback",
            reason="Destination probe is local-path only; keeping conservative chunks.",
            chunks=chunks,
        )
        return chunks, plan
    array_sources.configure(zarr_config.runtime_settings(config))
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(
            prefix=".mist-storage-plan-", dir=data.location
        ) as directory:
            try:
                for index, chunks in enumerate(candidates):
                    if (
                        plan["candidates"]
                        and time.perf_counter() - started >= options["max_seconds"]
                    ):
                        break
                    elapsed = _measure_layout(
                        Path(directory) / str(index),
                        sample,
                        chunks,
                        settings,
                        window,
                        options["read_trials"],
                    )
                    plan["candidates"].append({"chunks": chunks, "seconds_per_crop": elapsed})
                    print(f"Zarr storage probe: {chunks}, {elapsed:.4f} s/crop.", flush=True)
                median = config["preprocessing"].get("median_resampled_image_size") or list(
                    arrays[data_format.IMAGE].shape[:3]
                )
                chosen = choose_chunks(
                    plan["candidates"], window, median, options["latency_tolerance"]
                )
                plan.update(
                    selection="lowest read amplification within crop-latency tolerance",
                    median_shape=list(median),
                    latency_tolerance=options["latency_tolerance"],
                )
                plan.update(status="measured", chunks=chosen, seconds=time.perf_counter() - started)
            finally:
                array_sources.clear_zarr_cache()
    finally:
        # Release owned probe files before tempfile removes them on NFS.
        array_sources.clear_zarr_cache()
    return chosen, plan
