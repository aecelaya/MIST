Usage
===

## Overview

MIST is a **command-line tool** for medical image segmentation. The pipeline
consists of three main stages:

1. **Analysis** – Gathers dataset parameters such as target spacing,
   normalization settings, and foreground cropping. Produces a `config.json` file, which
   is required for the rest of the pipeline.

2. **Preprocessing** – Uses the parameters learned during analysis to preprocess
   the data (reorient, resample, normalize, etc.) and store it as NumPy
   arrays or a Zarr store.

3. **Training** – Trains models on the preprocessed data using five-fold cross
   validation, producing a set of models for inference.

MIST also provides commands for **inference**, **ensembling**,
**postprocessing**, **evaluation**, **ranking**, and **dataset conversion**.

## Running the full pipeline

`mist_run_all` runs `mist_analyze`, `mist_preprocess`, and `mist_train` in
order:

- `--data` (**required**): Path to your dataset JSON file.
- `--numpy` or `--zarr` (**one is required**): Where to save the preprocessed
  data, as NumPy files or a Zarr store. See
  [Preprocessed data formats](advanced_topics.md#preprocessed-data-formats).
- `--results` (**required**): Path to save pipeline outputs.

It also passes on these flags from the three commands below: `--nfolds`,
`--num-workers-analyze`, `--verify`, `--num-workers-preprocess`,
`--no-preprocess`, `--compute-dtms`, `--zarr-chunks`, `--zarr-shards`,
`--model`, `--patch-size`, `--loss`, `--composite-loss-weighting`, `--epochs`,
`--warmup-epochs`, `--batch-size-per-gpu`, `--learning-rate`, `--lr-scheduler`,
`--optimizer`, `--l2-penalty`, `--folds`, `--num-workers-evaluate`,
`--val-percent`, `--validate-every`, `--max-val-cases`, `--pretrained-weights`,
`--pretrained-config`, `--input-channel-strategy`, and `--overwrite`.

`mist_run_all` doesn't accept `--resume`, because it reruns the analysis. To
continue an interrupted run, use `mist_train --resume`.

!!! note

    The `results` directory and the `--numpy` or `--zarr` destination will be
    created automatically if they do not already exist.

### Example

Run the entire MIST pipeline with default arguments.

```console
mist_run_all --data /path/to/dataset.json \
             --numpy /path/to/preprocessed/data \
             --results /path/to/results
```

See below for more details about each command and how to run them individually.

## Output

The output of the MIST pipeline is stored in the `--results` directory, with
the following structure:

```text
results/
    checkpoints/                (fold checkpoints for --resume)
    logs/                       (TensorBoard logs)
    models/                     (trained model weights)
    predictions/                (cross-validation and test predictions)
    config.json
    fg_bboxes.csv
    train_paths.csv
    test_paths.csv              (only if test-data is set in dataset JSON)
    evaluation_paths.csv
    results.csv
```

### Breakdown of outputs

| File/Directory         | Description                                                                                                                      |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `checkpoints/`         | Per-fold training checkpoints used by `--resume` to continue interrupted runs.                                                   |
| `logs/`                | TensorBoard logs for each fold.                                                                                                  |
| `models/`              | Trained PyTorch model weights for each fold (`fold_0.pt`, `fold_1.pt`, …): the final-epoch model, or the best model if `val_percent` > 0. |
| `predictions/`         | Cross-validation predictions and test-set predictions (if a test set was provided).                                              |
| `config.json`          | Full pipeline configuration (target spacing, normalization, patch size, model, loss, etc.). Required by all downstream commands. |
| `fg_bboxes.csv`        | Foreground bounding box for each training image, used to restore predictions to original space.                                  |
| `train_paths.csv`      | Paths to training images/masks with assigned fold numbers.                                                                       |
| `test_paths.csv`       | Paths to test images/masks. Only produced when `test-data` is set in the dataset JSON.                                           |
| `evaluation_paths.csv` | Ground truth and prediction paths used for cross-validation evaluation.                                                          |
| `results.csv`          | Per-patient and aggregate evaluation metrics from cross-validation.                                                              |

## Analysis

The **analysis step** computes dataset parameters (target spacing, normalization
, patch size, etc.) and saves them to `config.json`.

!!! note

    The `config.json` file is **required** for all subsequent stages, including
    inference.

Run analysis alone with the `mist_analyze` command. This command has the
following arguments:

- `--data` (**required**): Path to your dataset JSON file.
- `--results` (**required**): Directory to save analysis outputs.
- `--nfolds`: How many folds to split the dataset into. _(default: 5)_
- `--num-workers-analyze`: Number of parallel workers for dataset analysis.
  _(default: 1)_
- `--verify`: Verify dataset integrity before analysis (checks headers,
  dimensions, and that all declared files are present).
- `--overwrite`: Overwrite an existing `config.json`. Without it,
  `mist_analyze` stops if one exists.

See [Data Format](getting_started.md#data-format) for the dataset JSON.

### Example

Run the MIST analysis pipeline.

```console
mist_analyze --data /path/to/dataset.json \
             --results /path/to/analysis/results
```

## Preprocessing

The second step in the MIST pipeline is to take the parameters gathered from the
analysis step and use them to preprocess the dataset. This step converts raw
NIfTI files into NumPy arrays, saved as `.npy` files or in a Zarr store, which
will be used for training.

The preprocessing stage requires the `config.json` file produced during the
analysis step.

To run the preprocessing portion of the MIST pipeline only, use the
`mist_preprocess` command. This command has the following arguments:

- `--results` (**required**): Path to the output of the analysis step.
- `--numpy` or `--zarr` (**one is required**): Where to save the preprocessed
  data. `--numpy` takes a folder and writes one `.npy` file per case and array.
  `--zarr` takes a local path or a URL such as `s3://` or `gs://` and writes a
  chunked, compressed Zarr store for partial patch reads. Performance depends
  on the dataset, filesystem, and job resources.
  `--zarr` needs `pip install "mist-medical[zarr]"`. See
  [Preprocessed data formats](advanced_topics.md#preprocessed-data-formats).
- `--zarr-chunks X Y Z`: Override the configured or automatically planned Zarr
  chunk shape. New configurations compare bounded crop reads before writing the
  full dataset. See [Zarr planning](zarr_planning.md).
- `--zarr-shards`: Store each Zarr array as one shard file holding all its
  chunks. Pass `false` for one file per chunk. When omitted, honors
  `preprocessing.zarr.shards` (new configs: `true`).
- `--num-workers-preprocess`: Number of parallel workers for preprocessing.
  _(default: 1)_
- `--compute-dtms`: Compute per-class Distance Transform Maps (DTMs) from ground
  truth masks. DTMs encode each voxel's signed distance, in millimetres, to the
  nearest label boundary and are required by certain loss functions (`bl`, `hdos`, `dwce`).
- `--no-preprocess`: Skip reorientation, cropping, resampling, and normalization;
  write the NIfTI arrays directly in the selected NumPy or Zarr format.
- `--overwrite`: Write into a `--numpy` folder that already has files, or
  replace an existing `--zarr` store. Without it, `mist_preprocess` stops.

!!! note

    Use `--no-preprocess` when your images are already fully preprocessed
    externally and stored as NIfTI files. MIST will read each image as-is and
    save its arrays directly in the selected format — reorientation, cropping,
    resampling, and normalization are all skipped. DTMs are still computed if
    `--compute-dtms` is also passed.

With `--numpy`, the output folder has `images`, `labels`, and, with
`--compute-dtms`, `dtms` folders of NumPy arrays, one per case. It also has a
`foreground` folder with the locations of each label class in each case, which
training uses to center patches on foreground without scanning every label. Data
preprocessed by MIST 2.x (including 2.5.0rc0) lacks this folder, and data from
2.4.0 or earlier also stores labels in a slower layout. Training still works, but
warns, and runs faster after `mist_preprocess` is run again (see
[Upgrading to 3.0](upgrading.md)). With `--zarr`, each case is a group in the
store holding the same arrays and foreground locations (see
[Preprocessed data formats](advanced_topics.md#preprocessed-data-formats)).

### Example

Run the MIST preprocessing pipeline and compute DTMs.

```console
mist_preprocess --results /path/to/analysis/results \
                --numpy /path/to/preprocessed/data \
                --compute-dtms
```

Or write a Zarr store, for training from a network filesystem:

```console
mist_preprocess --results /path/to/analysis/results \
                --zarr /path/to/preprocessed/data.zarr
```

## Training

The next step in the MIST pipeline is to take the preprocessed data and train
models using a cross validation scheme. Training produces a set of models that
can later be used for inference or ensemble prediction.

To run the training stage only, use the `mist_train` command. Flags that change
training settings also save the new value to `config.json`. Defaults below are
those of a new `config.json`; without the flag, `mist_train` uses whatever the
config says. This command has the following arguments:

- `--numpy` or `--zarr` (**one is required**): The preprocessed data, passed
  with the same flag `mist_preprocess` wrote it with. Passing a Zarr store to
  `--numpy`, or NumPy data to `--zarr`, stops with an error before training.
- `--results` (**required**): Path to the output of the analysis step, where
  training writes models, logs, and predictions.
- `--overwrite`: Train even if `results.csv` already exists. Without it,
  `mist_train` stops.

**Hardware:**

- `--num-workers-evaluate`: Number of parallel workers for the post-training
  evaluation step. _(default: `1`)_

!!! note

    MIST uses all GPUs visible to the process. To restrict which GPUs are used,
    set `CUDA_VISIBLE_DEVICES` before running MIST (e.g.,
    `CUDA_VISIBLE_DEVICES=0,1 mist_train ...`). On HPC clusters, the job
    scheduler sets this automatically. See
    [Multi-GPU training](advanced_topics.md#multi-gpu-training) for details.

**Model:**

- `--model`: Network architecture. _(default: `nnunet-plain`)_
- `--patch-size`: Patch size as three integers: `X Y Z`. Replaces the planned
  patch size (see
  [Patch and batch size selection](advanced_topics.md#patch-and-batch-size-selection)).

Two additional model options are configured under `model.params` in
`config.json` (not CLI flags): `use_deep_supervision` (`true` by default on
supported architectures) and `network_spatial_order` (`"xyz"` by default, or
`"zyx"` for checkpoints trained with nnU-Net's ZYX convention, such as
nnFoundation). See [Internal spatial order](advanced_topics.md#internal-spatial-order)
and [Deep supervision](advanced_topics.md#deep-supervision).

**Loss function:**

- `--loss`: Loss function for training. _(default: `dice_ce`)_
- `--composite-loss-weighting`: Weighting schedule for composite losses:
  `constant`, `linear`, or `cosine`. Resets the schedule's parameters in
  `config.json` to their defaults. _(default: none)_

Starting with MIST 3.1.1, new `mist_analyze` configs exclude background
from the Dice component of Dice+CE. Control this in
`config.json` with `training.loss.params`:

```json
"loss": {
  "name": "dice_ce",
  "params": { "exclude_background": true },
  "composite_loss_weighting": null
}
```

Set `exclude_background` to `false` to include background in Dice. CE
includes background either way. Existing configs that omit the field
keep background inclusion; preserve the saved setting when resuming a run.
Changing only this loss setting for a new training run does not require
new analysis or preprocessing. See [Loss parameters](advanced_topics.md#loss-parameters).

**Training loop:**

- `--epochs`: Number of epochs per fold. _(default: `1000`)_
- `--batch-size-per-gpu`: Batch size per GPU. _(default: planned at the first
  `mist_train`)_
- `--learning-rate`: Initial learning rate. _(default: `0.001`)_
- `--lr-scheduler`: `cosine`, `polynomial`, or `constant`. _(default:
  `cosine`)_
- `--warmup-epochs`: Number of linear warmup epochs before the main LR schedule
  begins. _(default: `20`)_
- `--optimizer`: `adamw`, `adam`, or `sgd`. _(default: `adamw`)_
- `--l2-penalty`: L2 penalty (weight decay). _(default: `0.0001`)_
- `--folds`: Which folds to train, e.g. `--folds 0 1`. If not provided, all
  folds are trained.
- `--val-percent`: Percentage of each fold's training data to set aside as a
  validation set. If above `0.0`, the model with the lowest smoothed validation
  loss is saved; otherwise, the held-out fold is used for validation and the
  final-epoch model is saved. See
  [Custom cross validation](advanced_topics.md#custom-cross-validation) for details.
  _(default: `0.0`)_
- `--validate-every`: Run validation every N epochs. With `--val-percent` above
  `0.0`, validation also runs on the last epoch. Without a validation split it
  doesn't, since the held-out fold is predicted right after training anyway.
  _(default: `25` for new configs)_
- `--max-val-cases`: Without a validation split, validate on at most N cases of
  the held-out fold, the same ones each time. The final predictions still cover
  every held-out case. _(default: `20` for new configs)_
- `--num-cpu-workers`: DataLoader workers per GPU, an explicit positive count or
  `auto`. New configs use `auto`; GPU Zarr runs calibrate workers against actual
  training speed, while NumPy and fallback paths use bounded defaults. See
  [Zarr configuration and planning](zarr_planning.md).
- `--resume`: Resume training from the latest checkpoint. See
  [Resuming training](#resuming-training) for details.

**Transfer learning**:

- `--pretrained-weights`: Path to a pretrained checkpoint to initialize the
  encoder from. Accepts a single fold checkpoint or the output of
  `mist_average_weights`. See
  [Transfer learning](advanced_topics.md#transfer-learning) for details.
- `--pretrained-config`: Path to the source model's `config.json`, used to
  validate encoder compatibility between source and target models. Optional but
  recommended; without it, MIST warns and skips the compatibility check.
- `--input-channel-strategy`: How to handle an input-channel mismatch between
  the source and target encoder. Choices: `average` (mean over source channels),
  `first` (use first source channel only), `skip` (keep random initialization).
  _(default: `average`)_

!!! note

    Gradient clipping norm (`training.grad_clip_norm`, default `1.0`) is
    configurable directly in `config.json` but is not exposed as a CLI flag.
    See [Optimizers](advanced_topics.md#optimizers) in the advanced topics
    for details.

### Example

Run the MIST training pipeline with custom training hyperparameters.

```console
mist_train --numpy /path/to/preprocessed/data \
           --results /path/to/results \
           --model mednext-base \
           --epochs 200 \
           --batch-size-per-gpu 4 \
           --learning-rate 1e-4 \
           --optimizer adamw
```

At the end of the training loop, MIST will run inference on the held out fold
and write the predictions to `predictions/train/raw` in `--results`. If this
invocation trained every configured fold (the default, and the case in the
example above), it then evaluates the results with the metrics specified in the
`evaluation` entry of the configuration file, saving the computed metrics to
`results.csv` in `--results`. If `--folds` was used to train only a subset of the
folds (e.g. one fold per node on an HPC cluster), this step is skipped instead —
see [Finalizing a distributed run](#finalizing-a-distributed-run) below.

### Resuming training

If a training run is interrupted (e.g., due to a preempted job, out-of-memory
error, or system crash), it can be resumed from the last completed epoch using
the `--resume` flag.

```console
mist_train --numpy /path/to/preprocessed/data \
           --results /path/to/results \
           --resume
```

MIST saves a checkpoint at the end of every completed epoch to
`results/checkpoints/fold_{fold}_checkpoint.pt`. The checkpoint stores the full
training state: model weights, optimizer state, learning rate scheduler state,
epoch index, global step, and the best and smoothed validation losses.

On resume:

- **Interrupted folds** are continued from the epoch after the last completed
  one. All training state is restored exactly, including the learning rate
  schedule.
- **Completed folds** (where the saved epoch equals the final epoch) are skipped
  automatically.
- **Missing checkpoints** (e.g., a fold that never started) fall back to
  training from scratch with a warning.

!!! warning

    `--resume` and `--overwrite` are mutually exclusive. Passing both will
    raise an error.

!!! note

    Checkpoints are written atomically — a temporary file is written first
    and then renamed into place, so a crash during the save itself will never
    leave a corrupted checkpoint on disk.

## Finalizing a distributed run

When each fold is trained as its own job — one fold (or a few) per node, sharing
a `--results` directory, e.g. `mist_train --folds 0 --results /shared/results`
on one node and `--folds 1` on another — `mist_train` skips its usual automatic
finalization step in each of those jobs, to avoid every node racing to overwrite
the same shared `results.csv` and test-set predictions. Instead, run
`mist_finalize` once yourself, after every per-fold job has finished, to
aggregate out-of-fold predictions into `results.csv` and run held-out test-set
inference (if a test set is configured). See
[Distributed training across nodes](advanced_topics.md#distributed-training-across-nodes-one-fold-per-node)
for the full workflow.

The `mist_finalize` command takes the following arguments:

- `--results` (**required**): Path to the MIST results directory shared by every
  per-fold job.
- `--num-workers-evaluate`: Number of parallel workers for evaluation.
  _(default: `1`)_
- `--device`: Device for held-out test-set inference (ignored if no test set is
  configured): `cpu`, `cuda`, or a CUDA index like `0`. _(default: `cuda`)_

### Example

```console
mist_finalize --results /shared/results --num-workers-evaluate 4
```

`mist_finalize` is safe to re-run. If a fold is still missing its model, it
warns and names the fold.

## Averaging Model Weights

`mist_average_weights` averages the weights of several fold models into one
checkpoint. Use it to make a single starting point for `--pretrained-weights`
(see [Transfer learning](advanced_topics.md#transfer-learning)). It isn't used
for inference: `mist_predict` ensembles the fold models in `models/` directly.

The `mist_average_weights` command takes the following arguments:

- `--weights` (**required**): Paths to two or more fold checkpoint files (`.pt`
  or `.pth`). Provide all folds from a cross-validation run, e.g.
  `fold_0.pt fold_1.pt ...`.
- `--output` (**required**): Output path for the averaged weights file (e.g.
  `pretrained_init.pt`).

### Example

```console
mist_average_weights --weights /path/to/results/models/fold_0.pt \
                                /path/to/results/models/fold_1.pt \
                                /path/to/results/models/fold_2.pt \
                     --output /path/to/pretrained_init.pt
```

## Inference

The main MIST pipeline is responsible for training and evaluating models. The
`mist_predict` command performs inference using trained MIST models on new data.

!!! note

    To use `mist_predict`, you need the models directory and config.json file
    from the output of the main MIST pipeline.

The `mist_predict` command uses the following arguments:

- `--models-dir`: (**required**) Path to the `models` directory in your results
  folder.
- `--config`: (**required**) Path to the `config.json` file in your results
  folder.
- `--paths-csv`: (**required**) Path to CSV file containing patient IDs and
  paths to imaging data. Must have an `id` column and one column per image type
  matching the dataset's image keys (e.g., `t1`, `t2`). See the table below for
  the required format.
- `--output`: (**required**) Path to directory containing predictions.
- `--device`: Device to run inference with. This can be `cpu`, `cuda`, or the
  integer ID of a specific GPU (i.e., `1`). `cuda` also means an AMD ROCm GPU.
  If the GPU isn't available, MIST warns and uses the CPU. _(default: `cuda`)_
- `--postprocess-strategy`: Path to postprocessing strategy JSON file. See below
  for more details on defining postprocessing strategies in MIST.
- `--output-probs`: If set, also write each patient's final (post
  fold/TTA-ensemble, pre-argmax) softmax probability volume, restored to the
  original image's space. See [Output layout](#output-layout) below for where
  these files are written. Use this to later combine probabilities across
  multiple models with `mist_ensemble --input-type probabilities`. _(default:
  off)_

Inference reuses `training.amp`, resolved against the current hardware, without
running the training precision benchmark. Whole-volume softmax and the default
averaging/restoration paths use FP32. See
[Automatic mixed precision](advanced_topics.md#automatic-mixed-precision).

Predictions are restored to the original physical reference grid before the
argmax. The 3.1 correction can change existing predictions without retraining;
see [Restoring predictions](advanced_topics.md#restoring-predictions-to-the-original-image-space).

For CSV formatted data, the CSV file must, at a minimum, have an `id` column
with the new patient IDs and one column for each image type. For example, for
the BraTS dataset, our CSV header would look like the following.

| id         | t1               | t2               | tc               | fl               |
| ---------- | ---------------- | ---------------- | ---------------- | ---------------- |
| Patient ID | Path to t1 image | Path to t2 image | Path to tc image | Path to fl image |

### Output layout

By default, `mist_predict` writes one discrete segmentation NIfTI per patient
directly under `--output`:

```
output/
└── <patient_id>.nii.gz   # discrete segmentation (one per patient)
```

When `--output-probs` is set, the discrete predictions and the probability
volumes are written to parallel, symmetric subdirectories instead:

```
output/
├── discrete/
│   └── <patient_id>.nii.gz        # discrete segmentation (one per patient)
└── probabilities/
    └── <patient_id>.nii.gz        # softmax probability volume (multi-component)
```

Each probability NIfTI is a multi-component volume of shape `(D, H, W, C)`,
where `C` is the number of classes (`model.params.out_channels` in
`config.json`). Component `i` holds the probability of training class index `i`
(0-indexed) — it is **not** remapped to the original dataset label values the
way the discrete output is. The volume is already resampled back into the
original image's space, so probability volumes from separate `mist_predict` runs
for the same patient are directly comparable voxel-for-voxel, which is what
`mist_ensemble --input-type probabilities` relies on.

### Example

Run inference with a postprocessing strategy file on GPU `2`.

```console
mist_predict --models-dir /path/to/models \
             --config /path/to/config.json \
             --paths-csv /path/to/data/paths.csv \
             --output /path/to/output/folder \
             --device 2 \
             --postprocess-strategy /path/to/postprocess.json
```

## Ensembling predictions from multiple models

`mist_ensemble` combines predictions from two or more separately trained MIST
models into a single consensus segmentation. This is useful when you have
trained models with different loss functions, architectures, or random seeds and
want to combine them without re-running inference. It supports two input types,
selected via `--input-type`:

- **`labels`** _(default)_ — combines discrete, post-argmax NIfTI label maps
  (e.g. the default output of `mist_predict`) via STAPLE or majority vote.
- **`probabilities`** — combines continuous, pre-argmax softmax probability
  volumes (written by `mist_predict --output-probs`) by averaging, then
  argmaxing once at the end. This preserves each model's confidence information,
  which majority vote/STAPLE discard by operating on already discretized labels.

!!! note

    Each input directory should contain one `.nii.gz` file per patient. All
    directories must contain the same set of patient files. For
    `--input-type probabilities`, point `--predictions` at the
    `probabilities/` subdirectories written by `mist_predict --output-probs`
    — not the `discrete/` ones.

The `mist_ensemble` command uses the following arguments:

- `--predictions`: (**required**) Two or more directories containing NIfTI
  predictions, one file per patient named `<patient_id>.nii.gz`.
- `--output`: (**required**) Directory where consensus predictions will be
  written.
- `--input-type`: Whether `--predictions` contains discrete label maps or
  probability volumes. _(default: `labels`)_
- `--config`: Path to a MIST `config.json`. **Required** when
  `--input-type probabilities`; used to remap class indices back to the original
  dataset labels. All ensembled models must share the same output label space —
  `mist_ensemble` only sees this one config, not each model's own.
- `--ensemble-backend`: Algorithm used to combine label maps
  (`--input-type labels` only). _(default: `staple`)_
- `--probability-ensemble-backend`: Algorithm used to combine probability
  volumes (`--input-type probabilities` only). _(default: `mean`)_
- `--num-workers-ensemble`: Number of parallel workers for ensembling.
  _(default: `1`)_

### Ensemble backends

| Backend         | Input type      | Description                                                                                                                                                                                                        |
| --------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `staple`        | `labels`        | STAPLE (Simultaneous Truth and Performance Level Estimation) — estimates each model's per-label sensitivity and specificity via EM to produce a principled consensus. Works for binary and multi-class label maps. |
| `majority_vote` | `labels`        | Assigns each voxel the label that appears most frequently across all inputs. Faster and simpler than STAPLE; useful as a sanity-check baseline. Ties are broken by assigning label 0 (background).                 |
| `mean`          | `probabilities` | Element-wise average of the per-class probability volumes, followed by a single argmax.                                                                                                                            |

### Example

Combine label-map predictions from three models trained with different loss
functions.

```console
mist_ensemble --predictions /path/to/pred_dice \
                            /path/to/pred_ce \
                            /path/to/pred_hdos \
              --output /path/to/ensemble_output \
              --ensemble-backend staple \
              --num-workers-ensemble 8
```

Combine probability volumes from two separately trained models (each run with
`mist_predict --output-probs`).

```console
mist_ensemble --predictions /path/to/model_a/probabilities \
                            /path/to/model_b/probabilities \
              --output /path/to/ensemble_output \
              --input-type probabilities \
              --config /path/to/model_a/config.json
```

## Postprocessing

MIST includes a flexible postprocessing utility that allows users to apply
custom postprocessing strategies to prediction masks. These strategies are
defined via a JSON file and support operations like removing small objects,
extracting connected components, and filling holes. This enables experimentation
with a range of postprocessing techniques to improve segmentation accuracy.

Postprocessing is run using the `mist_postprocess` command and uses the
following arguments:

- `--base-predictions` (**required**): Path to directory containing the base
  predictions to postprocess.
- `--output` (**required**): Root output directory. See
  [Output structure](#output-structure) below for details.
- `--postprocess-strategy` (**required**): Path to JSON file defining the
  sequence of postprocessing steps to apply.
- `--num-workers-postprocess` _(optional)_: Number of parallel workers for
  postprocessing. Defaults to `1`.
- `--num-workers-evaluate` _(optional)_: Number of parallel workers for
  evaluating postprocessed predictions. Only used when `--paths-csv` and
  `--eval-config` are provided. Defaults to `1`.
- `--paths-csv` _(optional)_: CSV with `id` and `mask` columns containing
  patient IDs and paths to ground truth masks. When provided alongside
  `--eval-config`, evaluation is automatically run on the postprocessed
  predictions. The `train_paths.csv` generated by `mist_analyze` can be passed
  here directly — any extra columns (e.g. image channel paths) are ignored.
- `--eval-config` _(optional)_: Path to an evaluation config JSON. Required when
  `--paths-csv` is provided. Accepts a full MIST `config.json` (the `evaluation`
  key is extracted automatically) or a standalone evaluation config.

### Output structure

Every `mist_postprocess` run produces the following layout under `--output`:

```
output/
├── predictions/        # postprocessed NIfTI masks (one per patient)
├── strategy.json       # copy of the strategy file used (for reproducibility)
└── postprocess_results.csv   # evaluation results (only when --paths-csv and
                              # --eval-config are provided)
```

### Strategy-based postprocessing

Postprocessing is configured using a JSON strategy file. Each strategy is a list
of steps, where each step includes the transformation name, the target labels, a
flag for whether the operation should be applied per label or across grouped
labels, and any additional parameters.

### Strategy file format

The strategy file is a JSON file containing a list of postprocessing steps. Each
step is a dictionary with the following required fields:

- **`transform`** (`str`): Name of the postprocessing transformation. Currently
  supported transformations are:
  - `remove_small_objects`: Remove connected components below a size threshold.
  - `fill_holes_with_label`: Fill interior holes in a mask with a specified
    label.
  - `get_top_k_connected_components`: Keep only the `k` largest connected
    components.
  - `replace_small_objects_with_label`: Replace small components with a
    different label instead of zeroing them out.

  Each transformation can be applied either **per label** (independently to each
  label) or **grouped** (treating all specified labels as one binary mask),
  controlled via the `per_label` flag.

  Each transform is registered in `transform_registry.py`. Custom transforms can
  be added by implementing a function there and decorating it with
  `@register_transform('name', metadata={...})`.

- **`apply_to_labels`** (`List[int]`): A list of label integers to which the
  transform should be applied. For example, `[1, 2]` applies the transform to
  labels 1 and 2. Use `[-1]` to apply to all non-zero labels.

- **`per_label`** (`bool`): Controls how the transform is applied to
  `apply_to_labels`:
  - `true` — apply the transform independently to each label.
  - `false` — group all specified labels into a single binary mask and apply the
    transform once.

  > **Note:** `replace_small_objects_with_label` always requires
  > `per_label: true` because each component must retain its original label
  > value.

- **`kwargs`** _(optional, `Dict[str, Any]`)_: Transform-specific keyword
  arguments. Valid kwargs for each transform are:

  | Transform                          | kwarg                               | Description                                                 | Default |
  | ---------------------------------- | ----------------------------------- | ----------------------------------------------------------- | ------- |
  | `remove_small_objects`             | `small_object_threshold`            | Minimum component size (voxels) to retain                   | `64`    |
  | `get_top_k_connected_components`   | `top_k_connected_components`        | Number of largest components to keep                        | `1`     |
  | `get_top_k_connected_components`   | `apply_morphological_cleaning`      | Apply erosion before and dilation after component selection | `false` |
  | `get_top_k_connected_components`   | `morphological_cleaning_iterations` | Number of erosion/dilation iterations                       | `2`     |
  | `fill_holes_with_label`            | `fill_holes_label`                  | Label value to assign to filled holes                       | `0`     |
  | `replace_small_objects_with_label` | `small_object_threshold`            | Maximum component size (voxels) to replace                  | `64`    |
  | `replace_small_objects_with_label` | `replacement_label`                 | Label to assign to small components                         | `0`     |

Below is an example strategy file that demonstrates several transformations:

```json
[
  {
    "transform": "remove_small_objects",
    "apply_to_labels": [1],
    "per_label": true,
    "kwargs": {
      "small_object_threshold": 64
    }
  },
  {
    "transform": "remove_small_objects",
    "apply_to_labels": [2, 4],
    "per_label": false,
    "kwargs": {
      "small_object_threshold": 100
    }
  },
  {
    "transform": "fill_holes_with_label",
    "apply_to_labels": [1, 2],
    "per_label": false,
    "kwargs": {
      "fill_holes_label": 1
    }
  },
  {
    "transform": "get_top_k_connected_components",
    "apply_to_labels": [4],
    "per_label": true,
    "kwargs": {
      "top_k_connected_components": 1,
      "apply_morphological_cleaning": true,
      "morphological_cleaning_iterations": 1
    }
  },
  {
    "transform": "replace_small_objects_with_label",
    "apply_to_labels": [1, 2, 4],
    "per_label": true,
    "kwargs": {
      "small_object_threshold": 50,
      "replacement_label": 0
    }
  }
]
```

### Examples

Run the postprocessing pipeline without evaluation:

```console
mist_postprocess --base-predictions /path/to/predictions \
                 --output /path/to/output \
                 --postprocess-strategy /path/to/strategy.json
```

Run the postprocessing pipeline and evaluate the results:

```console
mist_postprocess --base-predictions /path/to/predictions \
                 --output /path/to/output \
                 --postprocess-strategy /path/to/strategy.json \
                 --paths-csv /path/to/paths.csv \
                 --eval-config /path/to/config.json
```

## Evaluation

MIST provides a flexible command-line tool to evaluate prediction masks against
ground truth using various metrics. Metrics and their parameters are defined
entirely in a config JSON, giving you full per-class control without any
additional CLI flags.

To run the stand-alone evaluation pipeline, use `mist_evaluate` with the
following arguments:

- `--config` (**required**): Path to an evaluation config JSON. Accepts either a
  full MIST `config.json` (the `evaluation` key is extracted automatically) or a
  standalone evaluation config with the nested per-class structure shown below.
- `--paths-csv` (**required**): Path to CSV file containing patient IDs and
  paths to ground truth and predicted masks.
- `--output-csv` (**required**): Path to output CSV containing the computed
  metrics for each patient.
- `--num-workers-evaluate` _(optional)_: Number of parallel workers.
  _(default: 1)_
- `--validate` _(optional)_: Validate each mask pair before evaluation. Checks
  that images are 3D, have an integer or boolean dtype, and contain only labels
  defined in the config. Adds I/O overhead; recommended for external data you do
  not fully trust.

The paths CSV for the evaluation tool should have the following format:

| id         | mask                      | prediction         |
| ---------- | ------------------------- | ------------------ |
| Patient ID | Path to ground truth mask | Path to prediction |

### Evaluation config format

The `evaluation` entry in `config.json` (or a standalone config file) defines
one or more classes to evaluate. Each class specifies which label values to
include and which metrics to compute, along with any metric-specific parameters:

```json
{
  "class_name": {
    "labels": [1, 2, 3],
    "metrics": {
      "metric_name": {"param": value}
    }
  }
}
```

### Available metrics

| Metric key              | Description                                                 | Parameters                      |
| ----------------------- | ----------------------------------------------------------- | ------------------------------- |
| `dice`                  | Volumetric Sørensen–Dice coefficient                        | —                               |
| `haus95`                | 95th-percentile Hausdorff distance (mm)                     | —                               |
| `avg_surf`              | Average symmetric surface distance (mm)                     | —                               |
| `surf_dice`             | Surface Dice at a configurable tolerance                    | `tolerance` (mm, default `1.0`) |
| `lesion_wise_dice`      | BraTS-style lesion-wise Dice                                | see below                       |
| `lesion_wise_haus95`    | BraTS-style lesion-wise HD95 (mm)                           | see below                       |
| `lesion_wise_surf_dice` | BraTS-style lesion-wise surface Dice                        | see below                       |
| `lesion_wise_f1`        | Lesion **detection** F1 (harmonic mean of precision/recall) | see below                       |

#### Lesion-wise metric parameters

Lesion-wise metrics evaluate each GT lesion individually, track false positives,
and aggregate using `sum(scores) / (num_gt_above_thresh + num_fp)` — the same
formula used by the BraTS (Brain Tumor Segmentation) challenge. This scoring
penalizes both missed lesions and spurious predictions equally, regardless of
lesion size.

`lesion_wise_f1` instead scores lesion **detection**: a GT lesion above the
volume threshold is a true positive (TP) when a predicted component overlaps its
dilated footprint, undetected GT lesions are false negatives (FN), and unmatched
predicted components are false positives (FP), giving
`F1 = 2·TP / (2·TP + FP + FN)`. It uses the same `min_lesion_volume`,
`dilation_iters`, and `gt_consolidation_iters` parameters below (but not
`tolerance`), and is the detection metric used by the BraTS 2026 Brain
Metastases challenge.

| Parameter                | Default | Description                                                                                                                                                          |
| ------------------------ | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `min_lesion_volume`      | `10.0`  | Minimum GT lesion volume in mm³. Lesions smaller than this are excluded.                                                                                             |
| `dilation_iters`         | `3`     | Dilation iterations used to match predicted components to a GT lesion.                                                                                               |
| `gt_consolidation_iters` | `0`     | Dilation iterations for merging nearby GT lesions before analysis. Set equal to `dilation_iters` to replicate BraTS-style consolidation. `0` disables consolidation. |
| `tolerance`              | `1.0`   | Surface Dice tolerance in mm (`lesion_wise_surf_dice` only).                                                                                                         |

> **Penalization rules:** An undetected GT lesion (false negative) contributes
> `0` to the Dice / surface Dice numerator, or the image diagonal to the HD95
> numerator, and `1` to the denominator. Each spurious predicted lesion (false
> positive) is penalized identically.

### Example

Run the evaluation pipeline with Dice and HD95:

```console
mist_evaluate --config /path/to/config.json \
              --paths-csv /path/to/evaluation/paths.csv \
              --output-csv /path/to/output.csv
```

### BraTS-style lesion-wise evaluation example

The following standalone evaluation config replicates the BraTS glioma (GLI)
lesion-wise evaluation protocol for Whole Tumor (WT), Tumor Core (TC), and
Enhancing Tumor (ET). BraTS glioma label conventions: `1` = necrotic core, `2` =
peritumoral edema, `3` = enhancing tumor.

```json
{
  "whole_tumor": {
    "labels": [1, 2, 3],
    "metrics": {
      "lesion_wise_dice": {
        "min_lesion_volume": 50.0,
        "dilation_iters": 3,
        "gt_consolidation_iters": 3
      },
      "lesion_wise_haus95": {
        "min_lesion_volume": 50.0,
        "dilation_iters": 3,
        "gt_consolidation_iters": 3
      }
    }
  },
  "tumor_core": {
    "labels": [1, 3],
    "metrics": {
      "lesion_wise_dice": {
        "min_lesion_volume": 50.0,
        "dilation_iters": 3,
        "gt_consolidation_iters": 3
      },
      "lesion_wise_haus95": {
        "min_lesion_volume": 50.0,
        "dilation_iters": 3,
        "gt_consolidation_iters": 3
      }
    }
  },
  "enhancing_tumor": {
    "labels": [3],
    "metrics": {
      "lesion_wise_dice": {
        "min_lesion_volume": 50.0,
        "dilation_iters": 3,
        "gt_consolidation_iters": 3
      },
      "lesion_wise_haus95": {
        "min_lesion_volume": 50.0,
        "dilation_iters": 3,
        "gt_consolidation_iters": 3
      }
    }
  }
}
```

Save this as `brats_eval_config.json` and run:

```console
mist_evaluate --config brats_eval_config.json \
              --paths-csv /path/to/evaluation/paths.csv \
              --output-csv /path/to/brats_results.csv
```

## Ranking

`mist_rank` ranks two or more evaluation result CSVs (typically the outputs of
`mist_evaluate`) using a BraTS-style scheme. For each (patient, metric) cell the
strategies are ranked from best (1) to worst with average tie handling, then
aggregated by mean rank per strategy.

The tool is generic: it can rank any group of result CSVs that share the same
patient set and metric columns. Common use cases include comparing several
trained models, several postprocessing strategies, or several agent-proposed
configurations.

`mist_rank` infers each metric's direction (whether higher or lower values are
better) from MIST's metric registry, so no extra configuration is needed for
CSVs produced by `mist_evaluate`. Non-MIST metric columns can be handled by
supplying a JSON file via `--metric-direction-overrides`.

The `mist_rank` command takes the following arguments:

- `--results` (**required**): Two or more paths to evaluation result CSVs. All
  CSVs must share the same id column and metric columns.
- `--output-csv` (**required**): Path where the summary ranking CSV will be
  written. Columns: `strategy`, `average_rank`.
- `--names` _(optional)_: Friendly labels, one per `--results` CSV in the same
  order. Defaults to the file stem of each results CSV.
- `--output-detailed-csv` _(optional)_: Path for an additional per-metric
  breakdown CSV containing mean ranks per strategy per metric column.
- `--significance-csv` _(optional)_: Path for a pairwise significance matrix
  CSV. Entry `[A, B]` is the p-value for the one-sided Wilcoxon signed-rank test
  that strategy A's per-patient mean rank is significantly lower (better) than
  strategy B's. Diagonal entries are `NaN`. Lower p-values indicate stronger
  evidence that A outperforms B. Computed from the same rank tensor used for
  ranking — no extra evaluation required.
- `--metric-direction-overrides` _(optional)_: Path to a JSON file mapping
  metric column name to `"higher"` or `"lower"`. Required only for columns whose
  suffix does not match a registered MIST metric.
- `--id-column` _(optional)_: Name of the column identifying each patient.
  _(default: `id`)_

Aggregate summary rows automatically appended by `mist_evaluate` (`Mean`, `Std`,
`25th Percentile`, `Median`, `75th Percentile`) are stripped before ranking, so
result CSVs can be passed in directly without any preprocessing.

### Example

Rank three model evaluations:

```console
mist_rank --results results_modelA.csv results_modelB.csv results_modelC.csv \
          --names modelA modelB modelC \
          --output-csv ranked_summary.csv \
          --output-detailed-csv ranked_per_metric.csv \
          --significance-csv significance.csv
```

### Direction overrides example

If your CSV contains a custom metric whose name is not in the MIST registry,
provide its direction explicitly:

```json
{
  "WT_my_custom_metric": "higher",
  "WT_distance_to_centerline": "lower"
}
```

```console
mist_rank --results results_a.csv results_b.csv \
          --output-csv ranked.csv \
          --metric-direction-overrides directions.json
```

## Converting CSV and MSD Data

Several popular formats exist for different datasets, like the Medical
Segmentation Decathlon (MSD) or simple CSV files with file paths to images and
masks. To bridge the usability gap between these kinds of datasets and MIST, we
provide two dedicated conversion commands.

Both commands copy data into a MIST-compatible directory structure and generate
a `dataset.json` file. Paths inside the generated `dataset.json` are written as
relative paths, making the converted dataset portable across machines and cloud
environments.

### `mist_convert_msd`

Converts a Medical Segmentation Decathlon dataset.

| Argument                   | Required | Description                                                      |
| -------------------------- | -------- | ---------------------------------------------------------------- |
| `--source`                 | Yes      | Path to the MSD dataset directory (must contain `dataset.json`). |
| `--output`                 | Yes      | Directory to save the converted MIST-format dataset.             |
| `--num-workers-conversion` | No       | Number of parallel threads for file copying. _(default: 1)_      |

```console
mist_convert_msd --source /path/to/msd/dataset \
                 --output /path/to/mist/dataset
```

The MSD `dataset.json` is used to automatically populate the task name,
modality, labels, and class definitions in the generated MIST `dataset.json`.

### `mist_convert_csv`

Converts a CSV-format dataset.

| Argument                   | Required | Description                                                                  |
| -------------------------- | -------- | ---------------------------------------------------------------------------- |
| `--train-csv`              | Yes      | Path to training CSV with columns: `id`, `mask`, `image1` [, `image2`, ...]. |
| `--output`                 | Yes      | Directory to save the converted MIST-format dataset.                         |
| `--test-csv`               | No       | Path to optional test CSV with columns: `id`, `image1` [, `image2`, ...].    |
| `--num-workers-conversion` | No       | Number of parallel threads for file copying. _(default: 1)_                  |

```console
mist_convert_csv --train-csv /path/to/train.csv \
                 --output /path/to/mist/dataset \
                 --test-csv /path/to/test.csv
```

!!! note

    CSV conversion copies the data into MIST format but cannot infer task
    name, modality, labels, or class definitions automatically. After
    conversion, open the generated `dataset.json` and fill in the `task`,
    `modality`, `labels`, and `final_classes` fields before running
    `mist_analyze`.
