"""Configuration persistence, actual storage, overrides, and worker controls."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from mist.analyze_data.analyzer_utils import build_base_config
from mist.data_loading import generic_loader
from mist.preprocessing import preprocess
from mist.training.config_validation import find_config_problems
from mist.utils import data_format, zarr_config

pytest.importorskip("zarr")


@pytest.mark.parametrize("cli_override", [False, True])
def test_preprocessing_persists_the_layout_actually_written(tmp_path, monkeypatch, cli_override):
    config = build_base_config()
    config["dataset_info"].update(images=["CT"], labels=[0, 1], modality="ct")
    config["preprocessing"].update(skip=True, crop_to_foreground=False)
    config["preprocessing"]["zarr"].update(chunks=[7, 9, 11], shards=False)
    config["preprocessing"]["zarr"]["codec"]["clevel"] = 1
    results = tmp_path / "results"
    results.mkdir()
    (results / "config.json").write_text(json.dumps(config))
    pd.DataFrame([dict(id="p", CT="unused", mask="unused")]).to_csv(
        results / "train_paths.csv", index=False
    )
    pd.DataFrame([dict(id="p")]).to_csv(results / "fg_bboxes.csv", index=False)
    image = np.random.default_rng(7).normal(size=(12, 13, 14, 1)).astype("float32")
    label = np.zeros_like(image, dtype="uint8")
    monkeypatch.setattr(
        preprocess, "preprocess_example", lambda **kwargs: dict(image=image, mask=label, dtm=None)
    )
    monkeypatch.setattr(preprocess.concurrent.futures, "ProcessPoolExecutor", ThreadPoolExecutor)
    store = tmp_path / "data.zarr"
    ns = argparse.Namespace(
        results=str(results),
        numpy=None,
        zarr=str(store),
        zarr_chunks=[5, 6, 7] if cli_override else None,
        zarr_shards=True if cli_override else None,
        compute_dtms=False,
        no_preprocess=False,
        num_workers_preprocess=1,
    )
    preprocess.preprocess_dataset(ns)
    saved = json.loads((results / "config.json").read_text())
    record = zarr_config.store_record(data_format.from_args(ns))
    assert saved["preprocessing"]["data_format"] == "zarr"
    assert saved["preprocessing"]["zarr"]["chunks"] == record["chunks"]
    assert record["chunks"] == ([5, 6, 7] if cli_override else [7, 9, 11])
    assert saved["preprocessing"]["zarr"]["shards"] == cli_override
    import zarr

    array = zarr.open_array(str(store / "p/image"), mode="r")
    assert bool(array.shards) == cli_override
    np.testing.assert_array_equal(array[...], image)
    assert record["codec"]["clevel"] == 1
    assert find_config_problems(saved) == []


def test_runtime_record_preserves_other_plans_and_uses_store_metadata(tmp_path):
    config = build_base_config()
    config["planning"] = {"storage": {"marker": 1}, "data_loading": {"measurements": [1]}}
    record = data_format.zarr_record([8, 9, 10], "cli", False)
    store = str(tmp_path / "z")
    data_format.create_zarr_store(store, record)
    zarr_config.record_runtime(config, data_format.DataLocation("zarr", store))
    assert config["planning"]["storage"] == {"marker": 1}
    assert config["planning"]["data_loading"]["measurements"] == [1]
    assert config["preprocessing"]["zarr"]["chunks"] == [8, 9, 10]
    assert not config["preprocessing"]["zarr"]["shards"]
    assert config["planning"]["data_loading"]["settings"] == zarr_config.runtime_defaults()
    assert find_config_problems(config) == []


def test_older_configs_get_the_existing_runtime_defaults():
    assert zarr_config.runtime_settings({}) == zarr_config.runtime_defaults()
    assert zarr_config.storage_settings({})["chunks"] == "auto"


@pytest.mark.parametrize(
    "key,value",
    [
        ("read_threads", 4),
        ("read_threads", True),
        ("max_open_files", 0),
        ("prefetch_factor", 0),
        ("index_cache_mb", -1),
        ("local_cache", "false"),
    ],
)
def test_invalid_runtime_values_fail_clearly(key, value):
    with pytest.raises(ValueError):
        zarr_config.runtime_settings({"training": {"hardware": {"zarr": {key: value}}}})


def test_runtime_controls_reach_the_training_worker(tmp_path):
    store = str(tmp_path / "z")
    data_format.create_zarr_store(store, data_format.zarr_record([4, 4, 4], "cli"))
    image = np.ones((8, 8, 8, 1), dtype="float32")
    data_format.write_zarr_case(
        store, "p", {"image": image, "label": image.astype("uint8")}, [4, 4, 4], {}, []
    )
    settings = zarr_config.runtime_defaults()
    settings.update(read_threads=1, local_cache=False, prefetch_factor=2)
    iterator = generic_loader.get_training_dataset(
        image_paths=[store + "/p/image"],
        label_paths=[store + "/p/label"],
        dtm_paths=None,
        batch_size=1,
        roi_size=(4, 4, 4),
        labels=[],
        oversampling=0,
        seed=7,
        num_workers=1,
        rank=0,
        world_size=1,
        zarr_settings=settings,
    )
    try:
        assert iterator._data_loader.prefetch_factor == 2
        assert iterator._data_loader.dataset._zarr_settings == settings
        batch = iterator.next()[0]
        assert batch["image"].shape == (1, 1, 4, 4, 4)
    finally:
        iterator._iterator._shutdown_workers()


def test_auto_preprocessing_reuses_its_probe_case_once(tmp_path, monkeypatch):
    config = build_base_config()
    config["dataset_info"].update(images=["CT"], labels=[0, 1], modality="ct")
    config["preprocessing"].update(skip=True, crop_to_foreground=False)
    config["spatial_config"]["patch_size"] = [8] * 3
    results = tmp_path / "results"
    results.mkdir()
    (results / "config.json").write_text(json.dumps(config))
    patients = [dict(id=str(i), CT=str(i), mask=str(i)) for i in range(2)]
    pd.DataFrame(patients).to_csv(results / "train_paths.csv", index=False)
    pd.DataFrame([dict(id=str(i)) for i in range(2)]).to_csv(results / "fg_bboxes.csv", index=False)
    calls = []

    def prepare(**kwargs):
        calls.append(kwargs["mask_path"])
        return {
            "image": np.ones((20, 21, 22, 1), dtype="float32"),
            "mask": np.zeros((20, 21, 22, 1), dtype="uint8"),
            "dtm": None,
        }

    monkeypatch.setattr(preprocess, "preprocess_example", prepare)
    monkeypatch.setattr(preprocess.concurrent.futures, "ProcessPoolExecutor", ThreadPoolExecutor)
    ns = argparse.Namespace(
        results=str(results),
        numpy=None,
        zarr=str(tmp_path / "data.zarr"),
        zarr_chunks=None,
        zarr_shards=None,
        compute_dtms=False,
        no_preprocess=False,
        num_workers_preprocess=1,
    )
    preprocess.preprocess_dataset(ns)
    saved = json.loads((results / "config.json").read_text())
    assert sorted(map(str, calls)) == ["0", "1"]
    assert saved["planning"]["storage"]["status"] == "measured"
    assert saved["preprocessing"]["zarr"]["chunks"] == saved["planning"]["storage"]["chunks"]
    assert sorted(data_format.require_zarr().open_group(ns.zarr, mode="r").group_keys()) == [
        "0",
        "1",
    ]
