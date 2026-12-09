"""Tests for Zarr data: --numpy/--zarr flags, the format record, and Zarr reads.

The round-trip and loader tests preprocess the same fixture dataset twice, once
to NumPy files and once to a Zarr store with small, odd chunks so patches cross
chunk edges, and check that both give the same arrays and patches.
"""

import argparse
import builtins
import json
import multiprocessing
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from mist.cli import args as argmod
from mist.cli import preprocess_entrypoint as pre
from mist.cli import run_all_entrypoint as run_all
from mist.cli import train_entrypoint as tr
from mist.data_loading import array_sources
from mist.data_loading import generic_loader as gl
from mist.preprocessing import foreground_locations
from mist.training import training_utils
from mist.utils import data_format
from tests.fixtures.fixtures import generate_dataset
from tests.fixtures.harness import run_pipeline

# Odd chunk edges, smaller than the fixture images, so patches cross chunks.
_CHUNKS = (7, 6, 5)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _parser(add) -> argmod.ArgParser:
    parser = argmod.ArgParser()
    add(parser)
    return parser


@pytest.mark.parametrize("add", [argmod.add_preprocess_args, argmod.add_train_args])
def test_numpy_and_zarr_are_mutually_exclusive_and_required(add):
    """Exactly one of --numpy and --zarr must be passed."""
    parser = _parser(add)
    with pytest.raises(SystemExit):
        parser.parse_args(["--results", "r", "--numpy", "n", "--zarr", "z"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--results", "r"])
    ns = parser.parse_args(["--results", "r", "--zarr", "z"])
    assert ns.zarr == "z" and ns.numpy is None
    ns = parser.parse_args(["--results", "r", "--numpy", "n"])
    assert ns.numpy == "n" and ns.zarr is None


def test_run_all_accepts_zarr_and_passes_it_to_both_stages(monkeypatch):
    """mist_run_all takes --zarr once and hands it to preprocess and train."""
    calls = {}
    monkeypatch.setattr(run_all, "analyze_entry", lambda argv: calls.setdefault("analyze", argv))
    monkeypatch.setattr(run_all, "preprocess_entry", lambda argv: calls.setdefault("pre", argv))
    monkeypatch.setattr(run_all, "train_entry", lambda argv: calls.setdefault("train", argv))
    run_all.run_all_entry(
        ["--data", "d.json", "--results", "r", "--zarr", "s3://b/z", "--zarr-chunks", "8", "8", "4"]
    )
    assert calls["pre"][calls["pre"].index("--zarr") + 1] == "s3://b/z"
    assert calls["pre"][calls["pre"].index("--zarr-chunks") + 1 :][:3] == ["8", "8", "4"]
    assert calls["train"][calls["train"].index("--zarr") + 1] == "s3://b/z"
    assert "--numpy" not in calls["pre"] + calls["train"]
    assert "--zarr-shards" not in calls["pre"]
    calls.clear()
    run_all.run_all_entry(
        ["--data", "d", "--results", "r", "--zarr", "z", "--zarr-shards", "false"]
    )
    assert calls["pre"][calls["pre"].index("--zarr-shards") + 1] == "false"
    with pytest.raises(SystemExit):
        run_all._parse_run_all_args(["--data", "d", "--results", "r"])


def test_zarr_chunks_and_shards_need_zarr():
    """--zarr-chunks or --zarr-shards false with --numpy is a usage error."""
    with pytest.raises(SystemExit):
        pre._parse_preprocess_args(["--results", "r", "--numpy", "n", "--zarr-shards", "false"])
    with pytest.raises(SystemExit):
        pre._parse_preprocess_args(
            ["--results", "r", "--numpy", "n", "--zarr-chunks", "8", "8", "8"]
        )


# --------------------------------------------------------------------------- #
# Locations, chunks, and the missing extra
# --------------------------------------------------------------------------- #
def test_from_args_keeps_urls_and_makes_local_paths_absolute(tmp_path, monkeypatch):
    """URLs reach Zarr unchanged; local paths become absolute but aren't resolved."""
    url = data_format.from_args(argparse.Namespace(zarr="gs://bucket/data.zarr/"))
    assert url == data_format.DataLocation(data_format.ZARR, "gs://bucket/data.zarr")
    monkeypatch.chdir(tmp_path)
    local = data_format.from_args(argparse.Namespace(zarr="store.zarr", numpy=None))
    assert local.location == os.path.join(os.getcwd(), "store.zarr")
    numpy = data_format.from_args(argparse.Namespace(numpy="np"))
    assert numpy.format == data_format.NUMPY and numpy.flag == "--numpy"
    with pytest.raises(ValueError, match="exactly one"):
        data_format.from_args(argparse.Namespace(numpy="a", zarr="b"))


def test_chunk_shape_prefers_cli_then_half_patch_then_default():
    """Chunks come from --zarr-chunks, else half the patch, else 64."""
    config = {"spatial_config": {"patch_size": [128, 96, 20]}}
    assert data_format.chunk_shape(config, [8, 8, 8]) == ([8, 8, 8], "cli")
    assert data_format.chunk_shape(config) == ([64, 48, 16], "patch_size")
    assert data_format.chunk_shape({"spatial_config": {"patch_size": "auto"}}) == (
        [64, 64, 64],
        "default",
    )


def test_missing_zarr_names_the_extra(monkeypatch):
    """Without Zarr installed, --zarr says which extra to install."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "zarr":
            raise ImportError("No module named 'zarr'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"mist-medical\[zarr\]"):
        data_format.require_zarr()


@pytest.mark.parametrize("unsupported_version", ["2.18.3", "3.0.0", "3.1.5", "4.0.0"])
def test_old_zarr_is_rejected(monkeypatch, unsupported_version):
    """Unsupported Zarr versions fail clearly."""
    zarr = pytest.importorskip("zarr")
    monkeypatch.setattr(zarr, "__version__", unsupported_version)
    with pytest.raises(ImportError, match="Zarr 3"):
        data_format.require_zarr()


def test_case_ids_from_both_kinds_of_path():
    """Case IDs come from .npy stems and from Zarr group names."""
    assert data_format.case_id("/d/images/p1.npy") == "p1"
    assert data_format.case_id("gs://b/s.zarr/p1/label") == "p1"
    assert data_format.is_zarr_path("/s.zarr/p1/dtm")
    assert not data_format.is_zarr_path("/d/labels/label.npy")


# --------------------------------------------------------------------------- #
# Format record and mismatch errors
# --------------------------------------------------------------------------- #
def _zarr(location: str) -> data_format.DataLocation:
    return data_format.DataLocation(data_format.ZARR, location)


def _numpy(location: str) -> data_format.DataLocation:
    return data_format.DataLocation(data_format.NUMPY, location)


def test_zarr_flag_on_numpy_data_fails_early(tmp_path):
    """--zarr pointed at NumPy data says to pass --numpy."""
    pytest.importorskip("zarr")
    (tmp_path / "labels").mkdir()
    with pytest.raises(ValueError, match="--numpy instead of --zarr"):
        data_format.check_format(_zarr(str(tmp_path)))


def test_numpy_flag_on_zarr_store_fails_early(tmp_path):
    """--numpy pointed at a Zarr store says to pass --zarr."""
    pytest.importorskip("zarr")
    data_format.create_zarr_store(str(tmp_path), data_format.zarr_record([8, 8, 8], "cli"))
    with pytest.raises(ValueError, match="--zarr instead of --numpy"):
        data_format.check_format(_numpy(str(tmp_path)))


def test_numpy_record_with_other_format_is_rejected(tmp_path):
    """A NumPy folder whose record names another format is rejected."""
    data_format.write_numpy_record(tmp_path)
    data_format.check_format(_numpy(str(tmp_path)))
    (tmp_path / data_format.RECORD_FILE).write_text(json.dumps({"format": "zarr"}))
    with pytest.raises(ValueError, match="holds zarr data"):
        data_format.check_format(_numpy(str(tmp_path)))


def test_zarr_store_not_written_by_mist_or_missing(tmp_path):
    """Stores without MIST's record, newer stores, and missing stores fail clearly."""
    zarr = pytest.importorskip("zarr")
    zarr.open_group(str(tmp_path / "other"), mode="w")
    with pytest.raises(ValueError, match="wasn't written by mist_preprocess"):
        data_format.check_format(_zarr(str(tmp_path / "other")))
    record = data_format.zarr_record([8, 8, 8], "cli") | {"version": 99}
    data_format.create_zarr_store(str(tmp_path / "newer"), record)
    with pytest.raises(ValueError, match="newer MIST"):
        data_format.check_format(_zarr(str(tmp_path / "newer")))
    with pytest.raises(FileNotFoundError, match="No Zarr store"):
        data_format.check_format(_zarr(str(tmp_path / "missing")))


def test_train_entry_rejects_a_format_mixup(tmp_path):
    """mist_train fails before training when the flag doesn't match the data."""
    pytest.importorskip("zarr")
    results = tmp_path / "results"
    results.mkdir()
    for name in ("config.json", "train_paths.csv", "fg_bboxes.csv"):
        (results / name).write_text("{}")
    numpy_dir = tmp_path / "numpy"
    for sub in ("images", "labels"):
        (numpy_dir / sub).mkdir(parents=True)
    with pytest.raises(ValueError, match="--numpy instead of --zarr"):
        tr._ensure_required_artifacts(argparse.Namespace(results=str(results), zarr=str(numpy_dir)))

    store = tmp_path / "store"
    data_format.create_zarr_store(str(store), data_format.zarr_record([8, 8, 8], "cli"))
    with pytest.raises(ValueError, match="--zarr instead of --numpy"):
        tr._ensure_required_artifacts(argparse.Namespace(results=str(results), numpy=str(store)))
    assert tr._ensure_required_artifacts(
        argparse.Namespace(results=str(results), zarr=str(store))
    ) == (results.resolve(), False)


def test_preprocess_needs_overwrite_for_an_existing_store(tmp_path):
    """An existing local or URL store needs --overwrite."""
    pytest.importorskip("zarr")
    store = tmp_path / "store"
    data_format.create_zarr_store(str(store), data_format.zarr_record([8, 8, 8], "cli"))
    with pytest.raises(FileExistsError, match="--zarr store"):
        pre._prepare_preprocess_dirs(argparse.Namespace(zarr=str(store), overwrite=False))
    pre._prepare_preprocess_dirs(argparse.Namespace(zarr=str(store), overwrite=True))

    url = "memory://mist-test-overwrite/store"
    pre._prepare_preprocess_dirs(argparse.Namespace(zarr=url, overwrite=False))
    data_format.create_zarr_store(url, data_format.zarr_record([8, 8, 8], "cli"))
    with pytest.raises(FileExistsError, match="already holds a Zarr store"):
        pre._prepare_preprocess_dirs(argparse.Namespace(zarr=url, overwrite=False))
    pre._prepare_preprocess_dirs(argparse.Namespace(zarr=url, overwrite=True))


# --------------------------------------------------------------------------- #
# Preprocessing round trip
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def both_formats(tmp_path_factory) -> dict:
    """Preprocess the fixture dataset to NumPy files and to a Zarr store."""
    pytest.importorskip("zarr")
    root = tmp_path_factory.mktemp("zarr_round_trip")
    dataset = generate_dataset(root / "dataset")
    numpy_out = run_pipeline(dataset.dataset_json, root / "results_np", root / "numpy")
    zarr_out = run_pipeline(
        dataset.dataset_json,
        root / "results_zarr",
        root / "store.zarr",
        zarr=True,
        zarr_chunks=_CHUNKS,
    )
    ids = [str(pid) for pid in pd.read_csv(numpy_out.results_dir / "train_paths.csv")["id"]]
    numpy_data = _numpy(str(numpy_out.numpy_dir))
    zarr_data = _zarr(str(zarr_out.numpy_dir))
    config = json.loads((numpy_out.results_dir / "config.json").read_text())

    def paths(data, array):
        return training_utils.get_data_paths(data, array, ids)

    return {
        "ids": ids,
        "config": config,
        "numpy": {a: paths(numpy_data, a) for a in data_format.ARRAYS},
        "zarr": {a: paths(zarr_data, a) for a in data_format.ARRAYS},
        "numpy_data": numpy_data,
        "zarr_data": zarr_data,
    }


def test_zarr_store_matches_numpy_output(both_formats):
    """Every array and foreground location in the store equals the NumPy output."""
    labels = both_formats["config"]["dataset_info"]["labels"][1:]
    for array in data_format.ARRAYS:
        for npy, stored in zip(
            both_formats["numpy"][array], both_formats["zarr"][array], strict=True
        ):
            expected = np.load(npy)
            actual = array_sources.read_all(array_sources.open_array(stored))
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
    for npy, stored in zip(
        both_formats["numpy"]["label"], both_formats["zarr"]["label"], strict=True
    ):
        expected = foreground_locations.load(foreground_locations.path_for(npy), labels)
        actual = array_sources.load_foreground(stored, labels)
        assert expected is not None and actual is not None
        assert expected.keys() == actual.keys()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])


def test_zarr_store_records_its_layout(both_formats):
    """The root records the format and chunks; arrays are chunked and sharded."""
    import zarr

    location = both_formats["zarr_data"].location
    data_format.check_format(both_formats["zarr_data"])
    data_format.check_format(both_formats["numpy_data"])
    record = zarr.open_group(location, mode="r").attrs[data_format.RECORD_ATTRIBUTE]
    assert record["chunks"] == list(_CHUNKS) and record["chunk_source"] == "cli"
    assert record["codec"]["name"] == "blosc"
    image = zarr.open_array(both_formats["zarr"]["image"][0], mode="r")
    assert image.chunks == (*_CHUNKS, image.shape[3])
    assert image.shards is not None and all(
        s >= d for s, d in zip(image.shards, image.shape, strict=True)
    )
    assert Path(both_formats["numpy_data"].location, data_format.RECORD_FILE).is_file()


def test_get_data_paths_reports_missing_zarr_arrays(both_formats):
    """Missing cases are reported like missing .npy files."""
    data = both_formats["zarr_data"]
    with pytest.raises(FileNotFoundError, match="Missing 1 expected arrays"):
        training_utils.get_data_paths(data, data_format.IMAGE, ["nope"])
    assert training_utils.get_data_paths(data, data_format.IMAGE, ["nope"], must_exist=False) == [
        f"{data.location}/nope/image"
    ]
    numpy_paths = training_utils.get_data_paths(
        both_formats["numpy_data"], data_format.DTM, ["nope"], must_exist=False
    )
    assert numpy_paths[0].endswith("dtms/nope.npy")


def test_fold_sanity_check_pairs_zarr_paths_by_case(both_formats):
    """Image and label paths of a Zarr store pair up by case ID."""
    images, labels = both_formats["zarr"]["image"], both_formats["zarr"]["label"]
    training_utils.sanity_check_fold_data(
        fold=0,
        train_images=images[1:],
        train_labels=labels[1:],
        val_images=images[:1],
        val_labels=labels[:1],
        train_dtms=both_formats["zarr"]["dtm"][1:],
    )


def test_writing_a_case_that_fails_leaves_no_group(tmp_path, monkeypatch):
    """A failed write removes the case's group."""
    zarr = pytest.importorskip("zarr")
    store = str(tmp_path / "s")
    data_format.create_zarr_store(store, data_format.zarr_record([4, 4, 4], "cli"))

    def fail(*args):
        raise RuntimeError("disk full")

    monkeypatch.setattr(foreground_locations, "save_to_group", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        data_format.write_zarr_case(
            store, "p1", {"image": np.zeros((4, 4, 4, 1), np.float32)}, [4, 4, 4], {}, [1]
        )
    assert "p1" not in zarr.open_group(store, mode="r")


# --------------------------------------------------------------------------- #
# Loader: identical patches, lazy opening under fork and spawn
# --------------------------------------------------------------------------- #
def _dataset(paths: dict, config: dict, extract: bool = True) -> gl._PatchTrainingDataset:
    return gl._PatchTrainingDataset(
        image_paths=paths["image"],
        label_paths=paths["label"],
        dtm_paths=paths["dtm"],
        roi_size=(9, 8, 7),
        labels=config["dataset_info"]["labels"][1:],
        oversampling=0.6,
        extract_patches=extract,
        patch_margin=(2, 1, 3),
    )


def _seeded_items(dataset, monkeypatch, pad_on_device: bool, seed: int = 0) -> list[dict]:
    monkeypatch.setattr(gl, "_PAD_ON_DEVICE", pad_on_device)
    seeds = iter(range(seed, seed + 10_000))
    real = np.random.default_rng
    monkeypatch.setattr(gl.np.random, "default_rng", lambda *a: real(next(seeds)))
    try:
        return [dataset[i % len(dataset)] for i in range(4 * len(dataset))]
    finally:
        monkeypatch.setattr(gl.np.random, "default_rng", real)


@pytest.mark.parametrize("pad_on_device", [True, False])
def test_loader_patches_match_across_formats(both_formats, monkeypatch, pad_on_device):
    """The same random draws give the same patches from .npy files and Zarr."""
    config = both_formats["config"]
    expected = _seeded_items(_dataset(both_formats["numpy"], config), monkeypatch, pad_on_device)
    actual = _seeded_items(_dataset(both_formats["zarr"], config), monkeypatch, pad_on_device)
    for want, got in zip(expected, actual, strict=True):
        assert want.keys() == got.keys()
        for key in want:
            assert torch.equal(want[key], got[key]), key


def test_whole_volume_reads_match_across_formats(both_formats, monkeypatch):
    """Unpatched training examples and validation volumes match too."""
    config = both_formats["config"]
    whole = [
        _seeded_items(_dataset(both_formats[f], config, extract=False), monkeypatch, True)
        for f in ("numpy", "zarr")
    ]
    full = [
        gl._FullVolumeDataset(both_formats[f]["image"], both_formats[f]["label"])
        for f in ("numpy", "zarr")
    ]
    for want, got in [*zip(*whole, strict=True), *zip(full[0], full[1], strict=True)]:
        for key in want:
            assert torch.equal(want[key], got[key]), key


def test_zarr_arrays_are_opened_once_per_process(both_formats, monkeypatch):
    """A process opens each array once; a new process ID starts a new cache."""
    import zarr

    opened = []
    real_open = zarr.open_array
    monkeypatch.setattr(zarr, "open_array", lambda *a, **k: opened.append(a) or real_open(*a, **k))
    monkeypatch.setattr(array_sources, "_open_zarr_arrays", {})
    path = both_formats["zarr"]["image"][0]
    first = array_sources.open_array(path)
    assert array_sources.open_array(path) is first
    assert len(opened) == 1
    monkeypatch.setattr(array_sources.os, "getpid", lambda: -1)
    assert array_sources.open_array(path) is not first
    assert len(opened) == 2


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_zarr_loads_in_fork_and_spawn_workers(both_formats, context):
    """Workers started either way open the store themselves and read it."""
    if context not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{context} is not available here")
    # Open arrays in the parent first, so a forked worker inherits a full cache.
    for path in both_formats["zarr"]["image"]:
        array_sources.open_array(path)
    dataset = gl._FullVolumeDataset(both_formats["zarr"]["image"], both_formats["zarr"]["label"])
    loader = DataLoader(dataset, batch_size=1, num_workers=1, multiprocessing_context=context)
    expected = gl._FullVolumeDataset(both_formats["numpy"]["image"], both_formats["numpy"]["label"])
    for batch, want in zip(loader, expected, strict=True):
        assert torch.equal(batch["image"][0], want["image"])
        assert torch.equal(batch["label"][0], want["label"])


def test_unsharded_store_matches_too(both_formats, tmp_path_factory):
    """--zarr-shards false writes one file per chunk, with the same contents."""
    import zarr

    root = tmp_path_factory.mktemp("unsharded")
    dataset = generate_dataset(root / "dataset")
    out = run_pipeline(
        dataset.dataset_json,
        root / "results",
        root / "store.zarr",
        zarr=True,
        zarr_chunks=_CHUNKS,
        zarr_shards=False,
    )
    record = zarr.open_group(str(out.numpy_dir), mode="r").attrs[data_format.RECORD_ATTRIBUTE]
    assert record["shards"] == "none"
    for npy in both_formats["numpy"]["image"]:
        pid = Path(npy).stem
        array = zarr.open_array(f"{out.numpy_dir}/{pid}/image", mode="r")
        assert array.shards is None
        np.testing.assert_array_equal(array[...], np.load(npy))


@pytest.mark.parametrize("starts", [(1, 2, 3), (-3, -2, -1), (100, 100, 100)])
def test_concurrent_case_patch_preserves_images_labels_dtms_and_padding(both_formats, starts):
    """Parallel Zarr reads equal NumPy for interior, padded, and empty crops."""
    shape = (13, 12, 11)
    arrays = [
        array_sources.open_array(both_formats["zarr"][key][0]) for key in ["image", "label", "dtm"]
    ]
    expected = [
        gl._read_inside(array_sources.open_array(both_formats["numpy"][key][0]), starts, shape)
        for key in ["image", "label", "dtm"]
    ]
    actual, pad = gl._read_case_inside(arrays, starts, shape)
    assert pad == expected[0][1]
    for got, (want, _) in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_case_patch_reads_overlap_and_preserve_array_order():
    """All three array reads must start before any can finish."""
    barrier = threading.Barrier(3, timeout=5)

    class Source:
        def __init__(self, value):
            self.value = value

        def __getitem__(self, selection):
            barrier.wait()
            return np.full((2, 2, 2, 1), self.value, dtype=np.float32)

    outputs = array_sources.read_case_patch([Source(i) for i in range(3)], (slice(None),) * 3)
    assert [int(output[0, 0, 0, 0]) for output in outputs] == [0, 1, 2]


def test_concurrent_case_patch_propagates_read_errors():
    class Broken:
        def __getitem__(self, selection):
            raise OSError("broken shard")

    with pytest.raises(OSError, match="broken shard"):
        array_sources.read_case_patch([Broken(), Broken()], (slice(None),) * 3)


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_patch_workers_read_after_parent_started_zarr_threads(both_formats, context):
    """Worker processes must not reuse a thread pool inherited from the parent."""
    if context not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{context} is unavailable")
    paths = both_formats["zarr"]
    arrays = [array_sources.open_array(paths[key][0]) for key in ["image", "label"]]
    array_sources.read_case_patch(arrays, (slice(0, 3),) * 3)
    dataset = _dataset(paths, both_formats["config"])
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=1,
        multiprocessing_context=context,
        collate_fn=gl._collate_patches,
    )
    for batch in loader:
        samples = batch.get("_unpadded")
        image = samples[0]["image"] if samples else batch["image"]
        assert torch.isfinite(image).all()


def test_rewriting_a_store_in_the_same_process_reads_the_new_data(tmp_path):
    """Cached arrays, files, and shard indexes are dropped after a rewrite."""
    pytest.importorskip("zarr")
    store = str(tmp_path / "store.zarr")
    path = f"{store}/c/image"

    def write(value, shape, new_store=True):
        if new_store:
            data_format.create_zarr_store(store, data_format.zarr_record([4, 4, 4], "cli"))
        data_format.write_zarr_case(
            store, "c", {"image": np.full(shape, value, np.float32)}, [4, 4, 4], {}, [1]
        )

    write(1.0, (8, 8, 8, 1))
    first = array_sources.open_array(path)
    assert first.shape == (8, 8, 8, 1)
    assert float(np.asarray(first[0:2, 0:2, 0:2]).mean()) == 1.0

    # A whole new store at the same path, as mist_preprocess --overwrite writes.
    write(2.0, (10, 8, 8, 1))
    second = array_sources.open_array(path)
    assert second.shape == (10, 8, 8, 1)
    np.testing.assert_array_equal(array_sources.read_all(second), 2.0)

    # One case rewritten in place.
    write(3.0, (6, 8, 8, 1), new_store=False)
    third = array_sources.open_array(path)
    assert third.shape == (6, 8, 8, 1)
    np.testing.assert_array_equal(array_sources.read_all(third), 3.0)
    assert array_sources.open_array(path) is third
