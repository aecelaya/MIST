"""Where mist_preprocess writes its arrays, in which format, and how to find them.

MIST stores preprocessed data in one of two formats, picked by which flag is
passed to mist_preprocess and mist_train:

- ``--numpy DIR``: one ``.npy`` file per case and array, in ``DIR/images``,
  ``DIR/labels`` and ``DIR/dtms``, with foreground locations in
  ``DIR/foreground/<id>.npz``. A small ``DIR/mist_data_format.json`` records
  the format.
- ``--zarr STORE``: one Zarr v3 store. Each case is a group,
  ``STORE/<id>/``, holding the arrays ``image``, ``label``, and ``dtm`` (only
  with ``--compute-dtms``), and a ``foreground`` group with one array of voxel
  coordinates per class. The root group's ``mist_data_format`` attribute
  records the format, chunk shape, sharding, and codec.

Zarr arrays are chunked to about half the training patch along each spatial
axis, so the loader reads only the chunks a patch touches; that matters on
network filesystems, where reading whole volumes is slow. By default each array
is one shard, so a case is a few files rather than hundreds of chunk files
(``--zarr-shards false`` stores one file per chunk instead). ``STORE`` is
passed to Zarr unchanged except for expanding ``~`` and making local paths
absolute, so URLs such as ``s3://`` or ``gs://`` reach fsspec intact.

Data preprocessed before the record existed has no record and is treated as
NumPy data.
"""

import dataclasses
import functools
import json
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

NUMPY = "numpy"
ZARR = "zarr"

# Increase when the layout changes in a way older readers can't handle.
FORMAT_VERSION = 1

# The record: a file at the root of NumPy data, an attribute of a Zarr root.
RECORD_FILE = "mist_data_format.json"
RECORD_ATTRIBUTE = "mist_data_format"

# The arrays of a case. NumPy data keeps each kind in its own folder.
IMAGE = "image"
LABEL = "label"
DTM = "dtm"
ARRAYS = (IMAGE, LABEL, DTM)
NUMPY_FOLDERS = {IMAGE: "images", LABEL: "labels", DTM: "dtms"}

# Group inside each Zarr case that holds the foreground locations.
FOREGROUND_GROUP = "foreground"

# Spatial chunk edge used when neither --zarr-chunks nor a patch size is set.
# The patch is usually planned at the start of training, after preprocessing,
# and half of a typical 128-voxel patch is 64.
DEFAULT_CHUNK_EDGE = 64

# Smallest chunk edge chosen from a patch size. Tiny chunks mean many small
# reads per patch.
MIN_CHUNK_EDGE = 16

# Blosc with zstd and byte shuffle: a good ratio on float32 images and fast to
# decode.
CODEC = {"name": "blosc", "cname": "zstd", "clevel": 3, "shuffle": "shuffle"}

_INSTALL_HINT = (
    'Install it with `pip install "mist-medical[zarr]"` (needs Python 3.11 or '
    "newer, as Zarr 3 does)."
)


@dataclasses.dataclass(frozen=True)
class DataLocation:
    """Preprocessed data: its format and where it is.

    Attributes:
        format: NUMPY or ZARR.
        location: For NumPy, an absolute local directory. For Zarr, a local
            path or a URL, as Zarr and fsspec accept it.
    """

    format: str
    location: str

    @property
    def flag(self) -> str:
        """The command line flag that selects this format."""
        return f"--{self.format}"


def is_url(location: str) -> bool:
    """Whether a location is a URL (such as s3:// or gs://) rather than a path."""
    return "://" in location


def from_args(ns: Any) -> DataLocation:
    """Return the data location named by --numpy or --zarr.

    Args:
        ns: Parsed arguments with a ``numpy`` or ``zarr`` attribute. Namespaces
            built by hand with only ``numpy`` work too.

    Raises:
        ValueError: If neither or both are set.
    """
    numpy_dir = getattr(ns, "numpy", None)
    zarr_store = getattr(ns, "zarr", None)
    if bool(numpy_dir) == bool(zarr_store):
        raise ValueError("Pass exactly one of --numpy or --zarr.")
    if numpy_dir:
        return DataLocation(NUMPY, str(Path(numpy_dir).expanduser().resolve()))
    location = str(zarr_store).rstrip("/")
    if not is_url(location):
        location = os.path.abspath(os.path.expanduser(location))
    return DataLocation(ZARR, location)


def require_zarr() -> Any:
    """Import and return the zarr module, or explain how to install it.

    Raises:
        ImportError: If Zarr 3 isn't installed.
    """
    try:
        import zarr
    except ImportError as exc:
        raise ImportError(f"--zarr needs the Zarr package. {_INSTALL_HINT}") from exc
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", zarr.__version__)
    version = tuple(int(part) for part in match.groups()) if match else (0, 0, 0)
    if version < (3, 1, 6) or version[0] != 3:
        raise ImportError(
            f"--zarr needs Zarr 3.1.6 or newer within version 3, but Zarr {zarr.__version__} is installed. "
            + _INSTALL_HINT
        )
    return zarr


def chunk_shape(
    config: dict[str, Any],
    override: Sequence[int] | None = None,
) -> tuple[list[int], str]:
    """Choose the spatial chunk shape for Zarr arrays.

    Args:
        config: The MIST configuration.
        override: Chunk shape from --zarr-chunks, if given.

    Returns:
        The (x, y, z) chunk shape, and where it came from: "cli",
        "patch_size", or "default". Each case's arrays clip it to their shape.
    """
    if override:
        return [int(edge) for edge in override], "cli"
    patch = config.get("spatial_config", {}).get("patch_size")
    if isinstance(patch, (list, tuple)) and len(patch) == 3:
        return [max(MIN_CHUNK_EDGE, math.ceil(int(edge) / 2)) for edge in patch], "patch_size"
    return [DEFAULT_CHUNK_EDGE] * 3, "default"


def write_numpy_record(directory: str | Path) -> None:
    """Record that a directory holds NumPy data."""
    record = {"format": NUMPY, "version": FORMAT_VERSION}
    (Path(directory) / RECORD_FILE).write_text(json.dumps(record, indent=2) + "\n")


def zarr_record(
    chunks: Sequence[int],
    chunk_source: str,
    shards: bool = True,
    codec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The record saved in a Zarr store's root attributes."""
    zarr = require_zarr()
    return {
        "format": ZARR,
        "version": FORMAT_VERSION,
        "chunks": [int(edge) for edge in chunks],
        "chunk_source": chunk_source,
        "shards": "one per array" if shards else "none",
        "codec": dict(codec or CODEC),
        "zarr_version": zarr.__version__,
    }


# Counts Zarr writes in this process. Readers keep arrays, files, and shard
# indexes open between reads; a write can replace them, so readers drop what
# they hold when this changes (see mist.data_loading.array_sources).
_write_generation = 0


def write_generation() -> int:
    """How many times this process has created or rewritten Zarr data."""
    return _write_generation


def _mark_written() -> None:
    global _write_generation
    _write_generation += 1
    zarr_case_arrays.cache_clear()


def create_zarr_store(location: str, record: dict[str, Any]) -> None:
    """Create an empty Zarr store with the given record, replacing any store there."""
    zarr = require_zarr()
    zarr.open_group(location, mode="w", attributes={RECORD_ATTRIBUTE: record})
    _mark_written()


def zarr_store_exists(location: str) -> bool:
    """Whether a Zarr group exists at a location."""
    zarr = require_zarr()
    try:
        zarr.open_group(location, mode="r")
    except (FileNotFoundError, KeyError):
        return False
    return True


def _looks_like_numpy(location: str) -> bool:
    path = Path(location)
    return (path / RECORD_FILE).is_file() or (path / NUMPY_FOLDERS[LABEL]).is_dir()


def check_format(data: DataLocation) -> None:
    """Make sure the data at a location is in the format its flag says.

    Raises:
        ValueError: If the data is in the other format, or the Zarr store
            wasn't written by mist_preprocess.
        FileNotFoundError: If there's no Zarr store at the location.
        ImportError: If --zarr is used without Zarr installed.
    """
    if data.format == NUMPY:
        path = Path(data.location)
        if (path / "zarr.json").is_file():
            raise ValueError(
                f"{data.location} is a Zarr store, not NumPy data. Pass it with "
                "--zarr instead of --numpy."
            )
        record_file = path / RECORD_FILE
        if record_file.is_file():
            recorded = json.loads(record_file.read_text()).get("format")
            if recorded != NUMPY:
                raise ValueError(f"{data.location} holds {recorded} data, but --numpy was passed.")
        return

    zarr = require_zarr()
    try:
        root = zarr.open_group(data.location, mode="r")
    except (FileNotFoundError, KeyError) as exc:
        if not is_url(data.location) and _looks_like_numpy(data.location):
            raise ValueError(
                f"{data.location} holds NumPy data, not a Zarr store. Pass it with "
                "--numpy instead of --zarr."
            ) from exc
        raise FileNotFoundError(f"No Zarr store at {data.location}.") from exc
    record = root.attrs.get(RECORD_ATTRIBUTE)
    if not isinstance(record, dict) or record.get("format") != ZARR:
        raise ValueError(
            f"The Zarr store at {data.location} wasn't written by mist_preprocess "
            f"(its root has no {RECORD_ATTRIBUTE} attribute). Run mist_preprocess "
            "with --zarr to write it."
        )
    if int(record.get("version", 0)) > FORMAT_VERSION:
        raise ValueError(
            f"The Zarr store at {data.location} was written by a newer MIST "
            f"(format version {record['version']}). Upgrade MIST to read it."
        )


def is_zarr_path(path: str | Path) -> bool:
    """Whether a path names an array in a Zarr store rather than a .npy file."""
    path = str(path)
    return not path.endswith(".npy") and path.rsplit("/", 1)[-1] in ARRAYS


def case_id(path: str | Path) -> str:
    """The case ID in an array's path: the file stem, or the Zarr group name."""
    path = str(path)
    if is_zarr_path(path):
        return path.rsplit("/", 2)[-2]
    return Path(path).stem


def zarr_array_path(location: str, patient_id: str, array: str) -> str:
    """The path of one case's array in a Zarr store, as the loader takes it."""
    return f"{location}/{patient_id}/{array}"


@functools.lru_cache(maxsize=8)
def zarr_case_arrays(location: str) -> frozenset[str]:
    """Every ``<id>/<array>`` in a Zarr store.

    Listing a remote store reads every case's metadata, so the result is kept
    for the process; mist_train looks up paths several times per fold.
    """
    zarr = require_zarr()
    root = zarr.open_group(location, mode="r")
    return frozenset(name for name, _ in root.members(max_depth=1) if name.count("/") == 1)


def _chunks_for(shape: Sequence[int], spatial_chunks: Sequence[int]) -> tuple[int, ...]:
    """Clip a spatial chunk shape to an array, keeping every channel in one chunk."""
    spatial = tuple(
        max(1, min(int(c), int(s))) for c, s in zip(spatial_chunks, shape[:3], strict=True)
    )
    return (*spatial, *(int(s) for s in shape[3:]))


def write_zarr_case(
    location: str,
    patient_id: str,
    arrays: dict[str, Any],
    spatial_chunks: Sequence[int],
    foreground: dict[int | None, Any],
    foreground_labels: Sequence[int],
    shards: bool = True,
) -> None:
    """Write one case's arrays and foreground locations to a Zarr store.

    The case's group is replaced if it exists, and removed again if writing
    fails, so the store never holds a half-written case.

    Args:
        location: The Zarr store, created by create_zarr_store.
        patient_id: The case's ID, used as its group name.
        arrays: The (x, y, z, channels) arrays to write, keyed by IMAGE, LABEL,
            and optionally DTM.
        spatial_chunks: The (x, y, z) chunk shape before clipping.
        foreground: Foreground locations, as foreground_locations.find returns
            them.
        foreground_labels: The classes the locations were found for.
        shards: Store each array as one shard holding all its chunks, rather
            than one file per chunk.
    """
    import numpy as np
    from zarr.codecs import BloscCodec

    from mist.preprocessing import foreground_locations

    zarr = require_zarr()
    root = zarr.open_group(location, mode="r+")
    recorded_codec = root.attrs.get(RECORD_ATTRIBUTE, {}).get("codec", CODEC)
    codec = {key: value for key, value in recorded_codec.items() if key != "name"}
    group = root.create_group(patient_id, overwrite=True)
    _mark_written()
    try:
        for name, array in arrays.items():
            array = np.ascontiguousarray(array)
            chunks = _chunks_for(array.shape, spatial_chunks)
            # One shard per array: the chunk grid rounded up to cover the array.
            shard_shape = (
                tuple(
                    math.ceil(size / chunk) * chunk
                    for size, chunk in zip(array.shape, chunks, strict=True)
                )
                if shards
                else None
            )
            stored = group.create_array(
                name,
                shape=array.shape,
                dtype=array.dtype,
                chunks=chunks,
                shards=shard_shape,
                compressors=BloscCodec(**codec),
            )
            stored[...] = array
        foreground_locations.save_to_group(
            group.create_group(FOREGROUND_GROUP), foreground, foreground_labels
        )
    except BaseException:
        del root[patient_id]
        raise
