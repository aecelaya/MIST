"""Resolved storage and loader settings saved alongside the MIST configuration."""

import copy
from typing import Any

from mist.utils import data_format


def storage_defaults() -> dict[str, Any]:
    return {
        "chunks": "auto",
        "shards": True,
        "codec": dict(data_format.CODEC),
        "format_version": None,
        "zarr_version": None,
        "chunk_source": None,
    }


def runtime_defaults() -> dict[str, Any]:
    return {
        "read_threads": 3,
        "local_cache": True,
        "max_open_files": 256,
        "index_cache_mb": 8,
        "prefetch_factor": 4,
    }


def runtime_settings(config: dict[str, Any]) -> dict[str, Any]:
    settings = runtime_defaults()
    supplied = config.get("training", {}).get("hardware", {}).get("zarr", {})
    settings.update(supplied)
    for key in ("read_threads", "max_open_files", "prefetch_factor"):
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"training.hardware.zarr.{key} must be a positive integer.")
    if settings["read_threads"] > 3:
        raise ValueError("At most three arrays are read per crop; read_threads must be <= 3.")
    if not isinstance(settings["local_cache"], bool):
        raise ValueError("training.hardware.zarr.local_cache must be true or false.")
    value = settings["index_cache_mb"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("training.hardware.zarr.index_cache_mb must be a nonnegative integer.")
    return settings


def storage_settings(config: dict[str, Any], chunks=None, shards=None) -> dict[str, Any]:
    settings = storage_defaults()
    settings.update(copy.deepcopy(config.get("preprocessing", {}).get("zarr", {})))
    if chunks is not None:
        settings["chunks"] = list(chunks)
    if shards is not None:
        settings["shards"] = shards
    chosen = settings["chunks"]
    if chosen != "auto" and not (
        isinstance(chosen, (list, tuple)) and len(chosen) == 3
        and all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in chosen)
    ):
        raise ValueError("preprocessing.zarr.chunks must be 'auto' or three positive integers.")
    if not isinstance(settings["shards"], bool):
        raise ValueError("preprocessing.zarr.shards must be true or false.")
    codec = settings["codec"]
    if not isinstance(codec, dict) or codec.get("name") != "blosc":
        raise ValueError("preprocessing.zarr.codec must describe a Blosc codec.")
    # Let the codec validate its supported compressor and shuffle names too.
    from zarr.codecs import BloscCodec

    BloscCodec(**{key: value for key, value in codec.items() if key != "name"})
    return settings


def record_storage(config: dict[str, Any], record: dict[str, Any]) -> None:
    preprocessing = config.setdefault("preprocessing", {})
    preprocessing["data_format"] = record["format"]
    if record["format"] != data_format.ZARR:
        return
    preprocessing["zarr"] = {
        "chunks": list(record["chunks"]),
        "shards": record["shards"] != "none",
        "codec": copy.deepcopy(record["codec"]),
        "format_version": record["version"],
        "zarr_version": record["zarr_version"],
        "chunk_source": record.get("chunk_source"),
    }


def store_record(data: data_format.DataLocation) -> dict[str, Any]:
    if data.format == data_format.NUMPY:
        return {"format": data_format.NUMPY, "version": data_format.FORMAT_VERSION}
    data_format.check_format(data)
    root = data_format.require_zarr().open_group(data.location, mode="r")
    return dict(root.attrs[data_format.RECORD_ATTRIBUTE])


def record_runtime(config: dict[str, Any], data: data_format.DataLocation) -> None:
    record_storage(config, store_record(data))
    if data.format != data_format.ZARR:
        return
    hardware = config["training"]["hardware"]
    hardware["zarr"] = runtime_settings(config)
    plan = config.setdefault("planning", {}).setdefault("data_loading", {})
    plan.update({"format": data.format, "settings": copy.deepcopy(hardware["zarr"]),
                 "num_cpu_workers": hardware["num_cpu_workers"]})
