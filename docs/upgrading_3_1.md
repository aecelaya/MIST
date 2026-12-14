# Upgrading to 3.1

MIST 3.1 adds optional Zarr storage and automatic storage/loader planning, reduces
full-volume validation memory, and fixes prediction restoration on the native
physical grid. NumPy storage and existing checkpoints remain supported. This
page describes the 3.1 source; check the available PyPI version or Docker tag
before assuming a release has been published.

## Installation

The base package supports Python 3.10+. Zarr is recommended but optional, and
requires Python 3.11+ with Zarr `>=3.1.6,<4`. From a 3.1 source checkout:

```console
pip install -e ".[zarr]"
```

After 3.1.0 is published, install the release with
`pip install -U "mist-medical[zarr]==3.1.0"`. S3 and Google Cloud Storage stores
also need `s3fs` or `gcsfs`. The 3.1 Dockerfile installs the Zarr extra and verifies
its import; pin an available image tag or digest for reproducible runs.

## Existing preprocessing and splits

Keep the original `config.json`, `train_paths.csv`, `fg_bboxes.csv`, and model
weights when continuing an experiment. Converting storage does not require a
new `mist_analyze` run, which could replace your fold assignments. Preprocess
into a new destination, then train with the matching flag:

```console
mist_preprocess --results RESULTS --zarr /path/to/data.zarr
mist_train --results RESULTS --zarr /path/to/data.zarr --num-cpu-workers auto
```

For automatic storage planning in an older config, add
`preprocessing.zarr.chunks: "auto"` before preprocessing; the remaining Zarr
settings have defaults. Old configs without a Zarr section retain their earlier
half-patch/64-voxel layout selection. Explicit chunks and worker counts are
honored. Training reads the existing store metadata and never rechunks it.

New configs initialize `preprocessing.zarr` and `training.hardware.zarr` during
analysis. Preprocessing records chosen layout and measurements under
`planning.storage`; training calibrates workers after network, patch, batch, and
precision planning, recording results under `planning.data_loading`. Matching
measured plans can be reused on nodes with the same GPU and job limits. See
[Zarr configuration and planning](zarr_planning.md).

## Validation and inference

Validation still scores whole preprocessed volumes with sliding-window
inference and foreground-only Dice. FP32 terms are computed in bounded CPU
tiles with FP64 accumulation, preserving the existing formula and avoiding a
full-volume one-hot target. New configs cap monitoring at 20 held-out cases
when `val_percent` is 0; final fold predictions still cover every case. Existing
configs without `max_val_cases`, or with it set to `null`, retain whole-fold
monitoring.

The default mean inference path streams TTA/model averages on CPU. GPU softmax
OOM recovery reuses completed logits rather than repeating inference. Network
precision comes from `training.amp`, resolved against the current hardware;
inference does not repeat training precision benchmarking.

## Regenerate affected predictions

Earlier restoration could shift predictions when canonical flips were reversed
around rounded resampled extents, even if output headers matched the input.
MIST now reconstructs canonical origin/direction and samples the actual native
reference grid, including foreground crops and oblique directions.

Existing weights can be used to regenerate predictions and evaluations; this
fix does not require retraining or different training preprocessing. Preserve
old outputs when comparing the change. It corrects spatial placement, while
accuracy metrics can move in either direction. See
[Restoring predictions](advanced_topics.md#restoring-predictions-to-the-original-image-space).
