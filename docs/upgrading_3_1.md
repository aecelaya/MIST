# Upgrading to 3.1

MIST 3.1 adds Zarr storage with automatic storage and loader planning, reduces
validation and inference memory, and fixes prediction restoration on the
original image grid. NumPy storage and existing checkpoints remain supported.

## Installation

```console
pip install -U "mist-medical[zarr]==3.1.0"
```

We recommend Zarr: in our tests it trains as fast as NumPy and takes about 8x
less disk (KiTS: 255 GB as NumPy, about 30 GB as Zarr). It needs Python 3.11+;
the base package still supports Python 3.10. S3 and Google Cloud Storage stores
also need `s3fs` or `gcsfs`. The `mistmedical/mist:3.1.0` Docker image includes
Zarr.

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

Validation still scores whole volumes with foreground-only Dice, with the same
formula. It is now computed in tiles on the CPU, so large volumes no longer run
the GPU out of memory. With `val_percent` 0, new configs validate at most 20
held-out cases (`--max-val-cases`); the final fold predictions still cover every
case. Configs without `max_val_cases` validate the whole held-out fold, as
before.

Inference averages TTA and model predictions on the CPU, and if the
full-volume softmax runs out of GPU memory it finishes on the CPU without
rerunning the network.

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

## Changes on main after 3.1.0

The foreground-only training Dice default is an unreleased change on `main`;
it is not part of the published 3.1.0 package or Docker image.

New Dice+CE configs set `training.loss.params.exclude_background: true`.
Set it to `false` to include background in Dice. CE always includes background,
and validation remains foreground-only Dice. Existing configs without the
field retain background inclusion, so upgrading does not change their training
loss. Preserve the saved value when resuming an experiment.

To test the new setting in a fresh training run, reuse the existing preprocessing
and splits and set the field explicitly; no new `mist_analyze` or
`mist_preprocess` run is needed. See [Loss parameters](advanced_topics.md#loss-parameters)
and the [unreleased changelog](changelog.md#unreleased).
