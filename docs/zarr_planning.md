# Zarr configuration and planning

`mist_analyze` initializes `preprocessing.zarr` and `training.hardware.zarr` in
`config.json`. Zarr is optional in MIST 3.1 and needs Python 3.11+ with
`pip install "mist-medical[zarr]"` (Zarr `>=3.1.6,<4`). The base package still
supports Python 3.10 and NumPy storage. Old configurations use the existing
defaults when these sections are missing.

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

Worker count is per GPU. `read_threads` overlaps image, label and optional DTM
reads and ranges from 1 to 3. File and index caches are bounded per process and
assume immutable preprocessed stores. `prefetch_factor` counts training batches
per worker; full-volume validation retains its separate conservative limits.

Training records the effective controls under `planning.data_loading` while
preserving the patch/precision plan. Storage settings do not cause training to
rewrite an existing dataset.

## Automatic storage selection

New configurations start with `preprocessing.zarr.chunks: "auto"`. Preprocessing
selects a representative case by foreground-bounding-box volume and preprocesses
it once. A bounded crop of that case is used to compare native Zarr crop reads
for 32, 64, 128 and 256 voxel chunk candidates, clipped to median dimensions and
limited to 64 MiB of decoded data per array chunk. Probes use the configured
codec and sharding on the destination filesystem. The selected chunks and all
candidate measurements are saved under `planning.storage`. When measured crop
latencies are within 25% of the fastest candidate, selection prefers the lowest
estimated read amplification, including alignment and chunk padding. This favors
efficient partial reads when a warm sample gives little speed advantage to a
larger chunk. The estimate uses median volume dimensions and is recorded with
the measurements. The prepared case is
reused in the final output.

The probe defaults to 128 MiB of sample arrays, four timed reads per candidate,
and a 30-second soft budget. It never flushes filesystem caches. Sample-based
selection is an estimate of full-cohort behavior. URL stores retain conservative
chunks because the local filesystem probe is unavailable. Existing configs
without a Zarr section keep their previous layout-selection behavior.

Compression and sharding remain configurable; the planner currently tunes chunk
shape and keeps the configured Zstd/sharding defaults. Existing datasets are
never automatically rechunked during training.

## Automatic runtime selection

New configurations use `training.hardware.num_cpu_workers: "auto"`. On GPU Zarr
runs, training calibrates after model, patch, batch and precision are resolved.
A child process uses disposable model, optimizer and RNG state to measure the
actual augmented training loss, backward pass and optimizer step. It tests
candidate worker counts with paired case/crop draws and matching augmentation
seeds, in forward and reversed order. It includes a short
end-to-end training measurement and conservatively aggregates the worst observed
step time and waiting for each count across the repeats. It chooses the smallest
count within 5% of the
best observed step time that has sufficiently little loader waiting.

Candidates default to 4, 8 and 12 workers, bounded by CPU affinity, cgroup CPU
quota, GPU count, and a prefetched-crop budget of one quarter of the actual RAM
limit. Configuration controls are under `training.hardware.zarr.planning`.
Measurements and the resource/store/model fingerprint are saved under
`planning.data_loading`. Matching measured plans are reused, including on another
node with the same GPU and job limits, since the hostname is not part of the
fingerprint. Changing hardware,
store metadata, model, patch, precision or relevant controls triggers a new
calibration for automatic settings. The calibration is single-GPU; resource
quotas are divided by the training GPU count, and aggregate multi-GPU filesystem
contention is not fully reproduced by this probe.

NumPy uses the existing default of up to four workers. CPU-only runs and failed
or timed-out GPU calibrations fall back to bounded defaults and record a reason.
The loader test budget defaults to 120 seconds, plus compilation/warm-up time;
the child process has a hard timeout. Full training-cohort delivery is attempted
within this budget, but larger datasets or slow reads can shorten a trial.

Explicit counts are honored. Use `mist_train --num-cpu-workers N` to force a
count, or `--num-cpu-workers auto` to enable calibration for an older config.
The same flags are accepted by `mist_run_all`.
Automatic choices resolve to numeric values in the saved configuration and
retain their origin in the planning record.
