# Zarr configuration and planning

With `--zarr`, MIST plans two things automatically: the store's chunk shape,
during preprocessing, and the number of data loader workers, during the first
training run. Both choices are saved in `config.json` and reused. Zarr needs
Python 3.11+ and `pip install "mist-medical[zarr]"`.

## Settings

`mist_analyze` adds these sections to new configs:

```json
{
  "preprocessing": {
    "zarr": {
      "chunks": "auto",
      "shards": true,
      "codec": {"name": "blosc", "cname": "zstd", "clevel": 3, "shuffle": "shuffle"}
    }
  },
  "training": {
    "hardware": {
      "num_cpu_workers": "auto",
      "zarr": {
        "read_threads": 3,
        "local_cache": true,
        "max_open_files": 256,
        "index_cache_mb": 8,
        "prefetch_factor": 4
      }
    }
  }
}
```

- `chunks`: `"auto"` to plan, or `[X, Y, Z]`. `--zarr-chunks X Y Z` overrides it.
- `shards`: store each array as one file holding all its chunks.
  `--zarr-shards false` writes one file per chunk instead.
- `num_cpu_workers`: workers per GPU, `"auto"` or a number.
  `mist_train --num-cpu-workers N|auto` overrides it.
- `read_threads` (1–3): read the image, label and DTM of a patch concurrently.
- `local_cache`, `max_open_files`, `index_cache_mb`: per-worker caches of open
  shard files and shard indexes for local stores.
- `prefetch_factor`: training batches each worker prepares ahead.

Configs from before 3.1 have no Zarr sections. They keep the earlier chunk
layout (half the patch size, or 64 voxels per axis); to plan chunks instead, add
`"preprocessing": {"zarr": {"chunks": "auto"}}` before preprocessing.

## Chunk planning

When `chunks` is `"auto"`, `mist_preprocess --zarr` preprocesses one
representative case first and times crop reads from it on the destination
filesystem with 32, 64, 128 and 256 voxel chunks. Among the chunk sizes within
25% of the fastest, it picks the one that reads the least extra data around
each patch. The planning takes about 30 seconds, and the case is reused in the
final store.

The chosen layout is saved under `preprocessing.zarr` and the measurements under
`planning.storage`. URL stores (`s3://`, `gs://`) can't be timed locally, so they
use conservative chunks. Training reads the layout from the store and never
rechunks it; to change the layout, preprocess into a new store.

## Worker planning

When `num_cpu_workers` is `"auto"` and training uses a Zarr store on a GPU, the
first `mist_train` times real training steps with 4, 8 and 12 workers per GPU,
within the job's CPU and memory limits. It runs in a separate process, takes
about two minutes, and keeps the smallest count within 5% of the fastest step
time.

The choice is saved under `planning.data_loading` with a fingerprint of the
GPU, job limits, store and model. Later runs reuse it while the fingerprint
matches, including on other nodes with the same GPU and limits. NumPy data,
CPU-only runs and failed calibrations use up to 4 workers per GPU.
