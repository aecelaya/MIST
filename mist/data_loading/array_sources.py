"""Open preprocessed arrays from NumPy files or Zarr stores, behind one interface.

The generic loader names each case's arrays by a path string. A path ending in
``.npy`` is a NumPy file, memory-mapped read-only. A path ending in ``/image``,
``/label`` or ``/dtm`` is an array in a Zarr store (``<store>/<id>/<array>``,
see mist.utils.data_format), opened with Zarr. Both give an object that has
``shape`` and ``dtype`` and returns a NumPy array when sliced, so patch
extraction doesn't care which it gets.

Zarr arrays are opened the first time a process reads them and kept open in
that process, so each sample costs only the chunk reads, not a metadata read.
The cache is tied to the process ID: a DataLoader worker started by fork never
reuses arrays the parent opened, and a spawned worker starts with an empty
cache, so both start methods open their own arrays.
"""

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from mist.preprocessing import foreground_locations
from mist.utils import data_format

# Zarr arrays this process has opened, by path, and the process they belong to.
_open_zarr_arrays: dict[str, Any] = {}
_cache_pid: int | None = None
# data_format.write_generation() when the cached handles were opened.
_cache_generation = 0
_read_pool: ThreadPoolExecutor | None = None
_read_pool_pid: int | None = None
_USE_LOCAL_READ_CACHE = True
_read_threads = 3
_runtime_settings: dict[str, Any] | None = None


def clear_zarr_cache() -> None:
    """Release process-owned handles, for example before deleting probe stores."""
    global _read_pool, _runtime_settings
    _open_zarr_arrays.clear()
    if _read_pool is not None and _read_pool_pid == os.getpid():
        _read_pool.shutdown(wait=True)
    _read_pool = None
    _runtime_settings = None
    if hasattr(os, "pread"):
        from mist.data_loading import zarr_local

        zarr_local.clear_cache()


def configure(settings: dict[str, Any]) -> None:
    """Apply resolved settings in each worker before it opens any arrays."""
    global _read_threads, _USE_LOCAL_READ_CACHE, _runtime_settings, _read_pool
    if settings == _runtime_settings:
        return
    _open_zarr_arrays.clear()
    if _read_pool is not None and _read_pool_pid == os.getpid():
        _read_pool.shutdown(wait=True)
    _read_pool = None
    _read_threads = settings["read_threads"]
    _USE_LOCAL_READ_CACHE = settings["local_cache"]
    if hasattr(os, "pread"):
        from mist.data_loading import zarr_local

        zarr_local.clear_cache()
        zarr_local.MAX_OPEN_FILES = settings["max_open_files"]
        zarr_local.MAX_INDEX_BYTES = settings["index_cache_mb"] * 1024 * 1024
    _runtime_settings = dict(settings)


def _drop_stale_handles() -> None:
    """Forget open arrays and files if this process has written Zarr data since.

    A store rewritten at the same path (mist_preprocess --overwrite in a
    notebook, or a test) would otherwise keep reading the old metadata, files,
    and shard indexes.
    """
    global _cache_generation
    generation = data_format.write_generation()
    if generation == _cache_generation:
        return
    _open_zarr_arrays.clear()
    if hasattr(os, "pread"):
        from mist.data_loading import zarr_local

        zarr_local.clear_cache()
    _cache_generation = generation


def _open_zarr(path: str) -> Any:
    global _cache_pid
    if _cache_pid != os.getpid():
        _open_zarr_arrays.clear()
        _cache_pid = os.getpid()
    _drop_stale_handles()
    array = _open_zarr_arrays.get(path)
    if array is None:
        zarr = data_format.require_zarr()
        if _USE_LOCAL_READ_CACHE and hasattr(os, "pread") and not data_format.is_url(path):
            from mist.data_loading.zarr_local import TrainingLocalStore

            array = zarr.open_array(store=TrainingLocalStore(path), mode="r")
        else:
            array = zarr.open_array(path, mode="r")
        _open_zarr_arrays[path] = array
    return array


def open_array(path: str) -> Any:
    """Open one preprocessed (D, H, W, C) array without reading it.

    Returns:
        A read-only memory map for a .npy file, or a Zarr array. Slicing
        either reads only the part asked for.
    """
    if data_format.is_zarr_path(path):
        return _open_zarr(path)
    return np.load(path, mmap_mode="r")


def read_all(array: Any) -> np.ndarray:
    """Read a whole array opened by open_array into NumPy.

    A memory map is returned as is, so its pages are read as they're used.
    """
    if isinstance(array, np.ndarray):
        return array
    return np.asarray(array[...])


def load_foreground(
    label_path: str, labels: list[int] | None
) -> dict[int | None, np.ndarray] | None:
    """Load the saved foreground locations for a case, or None if there are none."""
    if labels is None:
        return None
    if data_format.is_zarr_path(label_path):
        case = label_path.rsplit("/", 1)[0]
        return foreground_locations.load_from_group(
            f"{case}/{data_format.FOREGROUND_GROUP}", labels
        )
    return foreground_locations.load(foreground_locations.path_for(label_path), labels)


def read_case_patch(arrays: Sequence[Any], selection: tuple[slice, ...]) -> list[np.ndarray]:
    """Read matching crops concurrently, preserving array order and exceptions.

    Called only for Zarr sources. A process owns one bounded pool, created lazily
    after fork/spawn, so images, labels, and optional DTMs can overlap I/O without
    starting threads per sample. Array handles still belong to the loader worker.
    """
    global _read_pool, _read_pool_pid
    if len(arrays) == 1:
        return [np.asarray(arrays[0][selection])]
    if _read_pool is None or _read_pool_pid != os.getpid():
        _read_pool = ThreadPoolExecutor(max_workers=_read_threads, thread_name_prefix="mist-zarr")
        _read_pool_pid = os.getpid()
    futures = [_read_pool.submit(array.__getitem__, selection) for array in arrays]
    return [np.asarray(future.result()) for future in futures]
