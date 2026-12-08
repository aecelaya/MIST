# Zarr configuration and planning

`mist_analyze` initializes `preprocessing.zarr` and `training.hardware.zarr` in
`config.json`. Old configurations use the existing defaults when these sections
are missing.

`mist_preprocess --zarr STORE` saves the actual chunk shape, sharding, codec,
format version and Zarr version under `preprocessing.zarr`. Explicit CLI chunk
and shard options override configuration values. Omitting `--zarr-shards` honors
`preprocessing.zarr.shards`. The store metadata is authoritative when training
uses an existing store.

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
      "num_cpu_workers": 8,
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

Worker count is per GPU. `read_threads` overlaps image, label and optional DTM
reads and ranges from 1 to 3. File and index caches are bounded per process and
assume immutable preprocessed stores. `prefetch_factor` counts training batches
per worker; full-volume validation retains its separate conservative limits.

Training records the effective controls under `planning.data_loading` while
preserving the patch/precision plan. Storage settings do not cause training to
rewrite an existing dataset.
