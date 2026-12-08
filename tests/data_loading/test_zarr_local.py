"""Read-only cache correctness, resource bounds, and active descriptor leases."""

import asyncio
import os

import pytest

pytest.importorskip("zarr")
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.storage import LocalStore

from mist.data_loading import zarr_local


@pytest.fixture(autouse=True)
def clear_resources():
    zarr_local.clear_cache()
    yield
    zarr_local.clear_cache()


@pytest.mark.parametrize(
    "byte_range",
    [
        None,
        RangeByteRequest(2, 8),
        RangeByteRequest(20, 25),
        OffsetByteRequest(4),
        SuffixByteRequest(3),
        SuffixByteRequest(100),
    ],
)
def test_cached_local_store_matches_zarr_byte_range_semantics(tmp_path, byte_range):
    (tmp_path / "shard").write_bytes(b"abcdefghijk")
    expected = asyncio.run(LocalStore(tmp_path, read_only=True).get("shard", byte_range=byte_range))
    store = zarr_local.TrainingLocalStore(tmp_path)
    for _ in range(3):
        actual = store.get_sync("shard", byte_range=byte_range)
        assert actual.to_bytes() == expected.to_bytes()
    assert store.get_sync("missing") is None


def test_eviction_cannot_close_an_active_read(tmp_path, monkeypatch):
    monkeypatch.setattr(zarr_local, "MAX_OPEN_FILES", 2)
    paths = [tmp_path / str(i) for i in range(5)]
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i]) * 10)
    lease, _ = zarr_local._lease(str(paths[0]))
    try:
        store = zarr_local.TrainingLocalStore(tmp_path)
        for i in range(1, 5):
            assert store.get_sync(str(i)).to_bytes() == bytes([i]) * 10
        assert len(zarr_local._files) <= 2
        assert os.pread(lease, 10, 0) == bytes([0]) * 10
    finally:
        os.close(lease)


def test_shard_index_cache_avoids_rereading_and_obeys_byte_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(zarr_local, "MAX_INDEX_BYTES", 8)
    for name in ["a", "b"]:
        (tmp_path / name).write_bytes(b"payloadINDEX!")
    reads = []
    real_pread = os.pread
    monkeypatch.setattr(zarr_local.os, "pread", lambda *a: reads.append(a) or real_pread(*a))
    store = zarr_local.TrainingLocalStore(tmp_path)
    for _ in range(2):
        assert store.get_sync("a", byte_range=SuffixByteRequest(6)).to_bytes() == b"INDEX!"
    assert len(reads) == 1
    assert store.get_sync("b", byte_range=SuffixByteRequest(6)).to_bytes() == b"INDEX!"
    assert zarr_local._index_bytes <= 8
    assert store.get_sync("a", byte_range=SuffixByteRequest(6)).to_bytes() == b"INDEX!"


def test_training_store_rejects_writes(tmp_path):
    with pytest.raises(ValueError, match="read-only"):
        zarr_local.TrainingLocalStore(tmp_path, read_only=False)
