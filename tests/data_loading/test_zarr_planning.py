"""Planner bounds, real storage probes, override preservation, and reuse."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mist.analyze_data.analyzer_utils import build_base_config
from mist.preprocessing import zarr_planning
from mist.training import data_loading_planning as runtime
from mist.utils import data_format, zarr_config

pytest.importorskip("zarr")


def config():
    c = build_base_config()
    c["dataset_info"].update(images=["CT"], labels=[0, 1])
    c["model"]["params"].update(in_channels=1, out_channels=2)
    c["spatial_config"]["patch_size"] = [128] * 3
    c["training"].update(amp=True, batch_size_per_gpu=2)
    c["training"]["hardware"]["num_gpus"] = 1
    return c


def store(tmp_path):
    path = str(tmp_path / "z")
    data_format.create_zarr_store(path, data_format.zarr_record([64] * 3, "cli"))
    return data_format.DataLocation("zarr", path)


def test_prefetch_candidates_obey_cpu_and_ram_quotas():
    c = config()
    assert runtime.worker_candidates(c, {"cpus": 24, "memory_bytes": 100 * 1024**3}) == [4, 8, 12]
    c["training"]["hardware"]["num_gpus"] = 4
    assert runtime.worker_candidates(c, {"cpus": 24, "memory_bytes": 100 * 1024**3}) == [4]
    assert runtime.worker_candidates(c, {"cpus": 2, "memory_bytes": 256 * 1024**2}) == [1]


def test_choose_smallest_configuration_that_keeps_training_fast():
    rows = [
        dict(workers=4, pipeline_seconds_per_step=0.15, loader_wait_seconds_per_step=0.05),
        dict(workers=8, pipeline_seconds_per_step=0.102, loader_wait_seconds_per_step=0.001),
        dict(workers=12, pipeline_seconds_per_step=0.10, loader_wait_seconds_per_step=0.001),
    ]
    assert runtime.choose_workers(rows, 0.10) == 8
    rows[1]["loader_wait_seconds_per_step"] = 0.02
    assert runtime.choose_workers(rows, 0.10) == 12


def test_manual_workers_do_not_run_a_benchmark(tmp_path, monkeypatch):
    c = config()
    c["training"]["hardware"]["num_cpu_workers"] = 7
    before = copy.deepcopy(c)
    monkeypatch.setattr(
        runtime, "resource_limits", lambda: pytest.fail("manual count must remain exact")
    )
    assert runtime.resolve_runtime(c, store(tmp_path), {}) is None
    assert c == before


def test_saved_plan_is_reused_without_benchmarking(tmp_path, monkeypatch):
    c = config()
    data = store(tmp_path)
    limits = {"cpus": 24, "memory_bytes": 100 * 1024**3}
    monkeypatch.setattr(runtime, "resource_limits", lambda: limits)
    signature = runtime.fingerprint(c, data, limits)
    c["planning"] = {
        "data_loading": dict(
            fingerprint=signature, status="measured", num_cpu_workers=8, workers_auto=True
        )
    }
    monkeypatch.setattr(runtime.subprocess, "run", lambda *a, **k: pytest.fail("must reuse plan"))
    runtime.resolve_runtime(c, data, {})
    assert c["training"]["hardware"]["num_cpu_workers"] == 8


def test_hardware_and_store_changes_invalidate_fingerprint(tmp_path):
    c = config()
    data = store(tmp_path)
    limits = {"cpus": 24, "memory_bytes": 100 * 1024**3}
    original = runtime.fingerprint(c, data, limits)
    assert runtime.fingerprint(c, data, {**limits, "memory_bytes": 200 * 1024**3}) != original
    c["spatial_config"]["patch_size"] = [64] * 3
    assert runtime.fingerprint(c, data, limits) != original


def test_identical_nodes_share_a_fingerprint(tmp_path, monkeypatch):
    """Same hardware under another hostname reuses the calibration."""
    c = config()
    data = store(tmp_path)
    limits = {"cpus": 24, "memory_bytes": 100 * 1024**3}
    monkeypatch.setattr("platform.node", lambda: "gpu012")
    monkeypatch.setenv("NODE_NAME", "gpu012")
    first = runtime.fingerprint(c, data, limits)
    monkeypatch.setattr("platform.node", lambda: "gpu013")
    monkeypatch.setenv("NODE_NAME", "gpu013")
    assert runtime.fingerprint(c, data, limits) == first


def test_failed_calibration_falls_back_without_changing_training_parameters(tmp_path, monkeypatch):
    c = config()
    original = copy.deepcopy(c)
    monkeypatch.setattr(runtime.hardware, "get_accelerator_type", lambda: "cuda")
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("failed"))
    )
    runtime.resolve_runtime(c, store(tmp_path), {})
    assert c["planning"]["data_loading"]["status"] == "fallback"
    assert c["training"]["hardware"]["num_cpu_workers"] <= 4
    for section in ["model", "spatial_config"]:
        assert c[section] == original[section]
    assert c["training"]["batch_size_per_gpu"] == original["training"]["batch_size_per_gpu"]


def test_successful_child_measurement_is_persisted(tmp_path, monkeypatch):
    c = config()
    monkeypatch.setattr(runtime.hardware, "get_accelerator_type", lambda: "cuda")
    result = dict(
        compute_seconds_per_step=0.10,
        candidates=[
            dict(workers=8, pipeline_seconds_per_step=0.101, loader_wait_seconds_per_step=0.001)
        ],
    )
    monkeypatch.setattr(
        runtime.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps(result))
    )
    runtime.resolve_runtime(c, store(tmp_path), {})
    assert c["training"]["hardware"]["num_cpu_workers"] == 8
    assert c["planning"]["data_loading"]["status"] == "measured"
    assert c["planning"]["data_loading"]["candidates"] == result["candidates"]


def test_storage_sample_and_chunks_are_memory_bounded():
    c = config()
    arrays = {
        "image": np.zeros((70, 80, 90, 4), dtype="float32"),
        "label": np.zeros((70, 80, 90, 1), dtype="uint8"),
    }
    sample = zarr_planning.sample_arrays(arrays, [206] * 3, 1024**2)
    assert sum(a.nbytes for a in sample.values()) <= 1024**2
    assert sample["image"].shape[:3] == sample["label"].shape[:3]
    assert all(
        np.prod(chunk) * 4 * 4 <= 64 * 1024**2
        for chunk in zarr_planning.candidate_chunks(c, (512, 512, 512, 4))
    )


def test_native_storage_probe_reads_real_arrays_and_cleans_owned_files(tmp_path):
    c = config()
    c["spatial_config"]["patch_size"] = [8] * 3
    data = data_format.DataLocation("zarr", str(tmp_path / "destination"))
    (tmp_path / "destination").mkdir()
    arrays = {
        "image": np.random.default_rng(3).normal(size=(20, 21, 22, 1)).astype("float32"),
        "label": np.zeros((20, 21, 22, 1), dtype="uint8"),
    }
    chunks, plan = zarr_planning.plan_storage(c, data, arrays, zarr_config.storage_settings(c))
    assert plan["status"] == "measured"
    assert chunks in [row["chunks"] for row in plan["candidates"]]
    assert not list((tmp_path / "destination").iterdir())


def test_legacy_config_without_workers_keeps_four_workers(tmp_path):
    c = config()
    del c["training"]["hardware"]["num_cpu_workers"]
    runtime.resolve_runtime(c, store(tmp_path), {})
    assert c["training"]["hardware"]["num_cpu_workers"] == 4


def test_numpy_auto_keeps_origin_and_does_not_benchmark(tmp_path, monkeypatch):
    c = config()
    monkeypatch.setattr(
        runtime, "resource_limits", lambda: {"cpus": 24, "memory_bytes": 100 * 1024**3}
    )
    monkeypatch.setattr(
        runtime, "fingerprint", lambda *args: pytest.fail("NumPy needs no Zarr benchmark")
    )
    runtime.resolve_runtime(c, data_format.DataLocation("numpy", str(tmp_path)), {})
    assert c["training"]["hardware"]["num_cpu_workers"] == 4
    assert c["planning"]["data_loading"]["workers_auto"]


def test_storage_selection_prefers_less_overread_when_timings_are_close():
    rows = [
        {"chunks": [32] * 3, "seconds_per_crop": 0.13},
        {"chunks": [64] * 3, "seconds_per_crop": 0.055},
        {"chunks": [128] * 3, "seconds_per_crop": 0.045},
    ]
    assert zarr_planning.choose_chunks(rows, [206] * 3, [600] * 3) == [64] * 3
    assert rows[1]["estimated_read_amplification"] < rows[2]["estimated_read_amplification"]
    assert zarr_planning.choose_chunks(rows, [206] * 3, [600] * 3, tolerance=0) == [128] * 3


def test_read_amplification_includes_padding_on_short_axes():
    assert zarr_planning.read_amplification([64] * 3, [68] * 3, [68] * 3) > 1
    assert zarr_planning.read_amplification([68] * 3, [68] * 3, [68] * 3) == 1


def test_calibration_crop_stream_is_paired_across_worker_counts(tmp_path):
    from mist.data_loading.generic_loader import get_training_dataset

    data = store(tmp_path)
    image = np.arange(20 * 21 * 22, dtype="float32").reshape(20, 21, 22, 1)
    for case in ["a", "b"]:
        data_format.write_zarr_case(
            data.location,
            case,
            {"image": image, "label": np.ones_like(image, dtype="uint8")},
            [4] * 3,
            {},
            [],
        )
    outputs = []
    for workers in [0, 1, 2]:
        iterator = get_training_dataset(
            image_paths=[data.location + "/" + case + "/image" for case in ["a", "b"]],
            label_paths=[data.location + "/" + case + "/label" for case in ["a", "b"]],
            dtm_paths=None,
            batch_size=2,
            roi_size=(8, 8, 8),
            labels=[],
            oversampling=0,
            seed=42,
            num_workers=workers,
            rank=0,
            world_size=1,
            _calibration_seed=7,
        )
        try:
            outputs.append([iterator.next()[0]["image"].clone() for _ in range(4)])
        finally:
            if workers:
                iterator._iterator._shutdown_workers()
    for output in outputs[1:]:
        for actual, expected in zip(output, outputs[0], strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
