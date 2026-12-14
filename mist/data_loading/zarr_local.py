"""Bounded local resources for immutable Zarr training data.

Use public Zarr store methods. Keep a small shard-index cache and reuse open
files, avoiding an NFS open/seek-to-end/close cycle for every byte range. A dup
leases each descriptor during a read, so eviction cannot close an active read.
Nothing is imported by the NumPy-only path.
"""

import asyncio
import atexit
import os
import threading
from collections import OrderedDict
from pathlib import Path

from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import LocalStore

MAX_OPEN_FILES = 256
MAX_INDEX_BYTES = 8 * 1024 * 1024
_lock = threading.Lock()
_process_lock = threading.Lock()
_pid = os.getpid()
_files: OrderedDict[str, tuple[int, int]] = OrderedDict()
_indices: OrderedDict[tuple[str, int], bytes] = OrderedDict()
_index_bytes = 0


def clear_cache() -> None:
    """Close idle cached descriptors and release cached shard indices."""
    global _index_bytes
    with _lock:
        for fd, _ in _files.values():
            os.close(fd)
        _files.clear()
        _indices.clear()
        _index_bytes = 0


def _after_fork() -> None:
    global _lock, _process_lock, _pid, _index_bytes
    # Locks and file descriptors inherited from a parent are not worker state.
    for fd, _ in _files.values():
        os.close(fd)
    _files.clear()
    _indices.clear()
    _index_bytes = 0
    _lock = threading.Lock()
    _process_lock = threading.Lock()
    _pid = os.getpid()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(clear_cache)


def _ensure_process() -> None:
    global _pid
    if _pid != os.getpid():
        with _process_lock:
            if _pid != os.getpid():
                clear_cache()
                _pid = os.getpid()


def _lease(path: str) -> tuple[int, int]:
    _ensure_process()
    with _lock:
        entry = _files.pop(path, None)
        if entry is None:
            fd = os.open(path, os.O_RDONLY)
            try:
                size = os.fstat(fd).st_size
            except BaseException:
                os.close(fd)
                raise
            entry = (fd, size)
        _files[path] = entry
        while len(_files) > MAX_OPEN_FILES:
            _, (old_fd, _) = _files.popitem(last=False)
            os.close(old_fd)
        return os.dup(entry[0]), entry[1]


def _read(path: str, byte_range) -> bytes:
    global _index_bytes
    _ensure_process()
    if byte_range is None and Path(path).name in {"zarr.json", ".zarray", ".zattrs"}:
        return Path(path).read_bytes()
    cache_key = (path, byte_range.suffix) if isinstance(byte_range, SuffixByteRequest) else None
    if cache_key is not None:
        with _lock:
            cached = _indices.pop(cache_key, None)
            if cached is not None:
                _indices[cache_key] = cached
                return cached
    fd, size = _lease(path)
    try:
        if byte_range is None:
            start, end = 0, size
        elif isinstance(byte_range, RangeByteRequest):
            start, end = byte_range.start, min(size, byte_range.end)
        elif isinstance(byte_range, OffsetByteRequest):
            start, end = byte_range.offset, size
        elif isinstance(byte_range, SuffixByteRequest):
            start, end = max(0, size - byte_range.suffix), size
        else:
            raise TypeError(f"Unexpected byte range: {byte_range}.")
        parts = []
        while start < end:
            part = os.pread(fd, end - start, start)
            if not part:
                break
            parts.append(part)
            start += len(part)
        result = b"".join(parts)
    finally:
        os.close(fd)
    if cache_key is not None and len(result) <= MAX_INDEX_BYTES:
        with _lock:
            previous = _indices.pop(cache_key, None)
            if previous is not None:
                _index_bytes -= len(previous)
            _indices[cache_key] = result
            _index_bytes += len(result)
            while _index_bytes > MAX_INDEX_BYTES:
                _, value = _indices.popitem(last=False)
                _index_bytes -= len(value)
    return result


class TrainingLocalStore(LocalStore):
    """Read-only LocalStore with bounded, process-local file and index reuse."""

    def __init__(self, root: str | Path, *, read_only: bool = True):
        if not read_only:
            raise ValueError("TrainingLocalStore is read-only.")
        super().__init__(root, read_only=True)

    def get_sync(self, key, *, prototype=None, byte_range=None):
        prototype = prototype or default_buffer_prototype()
        try:
            return prototype.buffer.from_bytes(_read(str(self.root / key), byte_range))
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return None

    async def get(self, key, prototype=None, byte_range=None):
        await self._ensure_open()
        return await asyncio.to_thread(
            self.get_sync, key, prototype=prototype, byte_range=byte_range
        )
