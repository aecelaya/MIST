# Changelog

All notable changes to MIST are listed here, newest first. MIST follows
[semantic versioning](https://semver.org/) from 2.3.0 onward.

## Unreleased

### Experimental reformulated SDDL branch

- **Stable far-field BCE for both SDDL variants.** Evaluate foreground
  class-vs-rest BCE directly from logits in float32, preserving gradients on
  saturated false positives without the `log(1-p)` clamp. The target band,
  reductions, and composite weights are unchanged. Document the 26-neighbour
  morphology, distinguish the surrogate from NSD, and clarify that in-band
  Dice and multiclass coupling do not guarantee corrective gradients.
- **New surface term for `volumetric_sddl` and `vessel_sddl`.** It now takes
  Dice inside a tolerance band of `tau_mm` around the ground-truth surface and
  mean cross entropy beyond it, instead of the Dice of dilated soft boundaries
  of the prediction. The target-only band avoids gradients through the
  prediction's min/max morphology and penalizes false positives in absent
  classes. The band is an ellipsoid in millimetres. `boundary_ksize`
  is gone; `far_weight` (default 1) weights the term beyond the band. See
  [Loss functions](https://mist-medical.readthedocs.io/en/latest/advanced_topics/#loss-functions).

## 3.1.2 — 2026-12-30

Configurable internal network spatial order (`"xyz"` or `"zyx"`) and
configurable deep supervision across supported architectures. Existing
configurations and checkpoints keep their previous behavior.

### Added

- **Configurable internal spatial order.** `model.params.network_spatial_order`
  selects `"xyz"` (default) or `"zyx"` across all built-in architectures while
  keeping MIST's XYZ external interface. With `"zyx"`, `MISTModel.forward()`
  transposes inputs before the encoder and restores predictions and auxiliary
  outputs after the decoder during training, validation, and inference; the
  model registry reverses `patch_size` and `target_spacing` internally for
  adaptive topology and Primus positional grids. Checkpoint parameter names are
  unchanged and no re-preprocessing is needed. `--pretrained-config` validates
  that source and target spatial orders match, and non-default values appear in
  the training summary. See
  [Internal spatial order](https://mist-medical.readthedocs.io/en/latest/advanced_topics/#internal-spatial-order).
- **Configurable deep supervision.** `model.params.use_deep_supervision`
  defaults to `true` and can be set to `false` in `config.json` to train using
  only the full-resolution prediction across all nnU-Net, ResEnc, MedNeXt,
  FMG-Net, and W-Net variants (including pocket models and aliases). Patch and
  batch memory planning account for it, config validation checks `model.params`
  values and close-match typos, and the training summary reports when deep
  supervision is off. See
  [Deep supervision](https://mist-medical.readthedocs.io/en/latest/advanced_topics/#deep-supervision).

## 3.1.1 — 2026-12-21

New defaults for Dice + CE and alpha schedules, configurable loss parameters,
distance maps in millimetres, and fixes to the experimental SDDL losses.

### Added

- **Loss parameters in the config.** `training.loss.params` passes keyword
  arguments to the loss, such as `{"tau_mm": 2.0}` for the SDDL losses. Training
  stops at startup on a name the loss doesn't accept. Switching losses with
  `--loss` keeps `exclude_background` (except for `dice`) and clears the rest. See
  [Loss parameters](https://mist-medical.readthedocs.io/en/latest/advanced_topics/#loss-parameters).

### Changed

- **New configs leave background out of the Dice term.** `mist_analyze` now
  writes `training.loss.params.exclude_background: true` for Dice + CE, which
  slightly improved tumor Dice on LiTS and KiTS. Cross entropy still includes
  background. Existing configs behave as before.
- **Decaying alpha schedules end at 0.3 instead of 0.** With `linear` and
  `cosine`, Dice + CE now keeps some weight to the end of training; without it,
  small structures were under-segmented in our tests. Configs that already store
  `end_val` are unchanged.
- **Distance maps are in millimetres.** `--compute-dtms` now accounts for voxel
  spacing, which matters on anisotropic data. Existing DTMs still work; rerun
  preprocessing with `--compute-dtms` to update them.

### Fixed

- MIST now requires `torch<2.16`. PyTorch 2.16 removed a function that MONAI uses,
  so importing MIST's models failed on new installs.
- The SDDL losses skip classes that are absent from a patch. Each one used to
  add a constant to the loss without contributing a gradient.
- `vessel_sddl` applied the scheduled alpha twice. Alpha now only balances the
  clDice composite against the surface term, and the new `cldice_alpha`
  (default 0.5) sets the mix inside the composite.

## 3.1.0 — 2026-12-13

Zarr storage for preprocessed data, with automatic chunk and loader-worker
planning, plus fixes for shifted predictions and for validation and inference
memory. Install with `pip install "mist-medical[zarr]"`.

### Added

- **Zarr stores for preprocessed data (recommended).** `mist_preprocess`,
  `mist_train`, and `mist_run_all` take `--zarr STORE` as an alternative to
  `--numpy DIR`; pass exactly one. A store holds one group per case with
  chunked, Blosc-compressed `image`, `label`, and `dtm` arrays and the case's
  foreground locations, so training reads only the chunks a patch overlaps. In
  our tests Zarr trained as fast as NumPy and took about 8x less disk (KiTS:
  255 GB as NumPy, about 30 GB as Zarr). `STORE` can be a local path or a URL
  such as `s3://` or `gs://`. Install with `pip install "mist-medical[zarr]"`
  (Python 3.11 or newer). See
  [Preprocessed data formats](https://mist-medical.readthedocs.io/en/latest/advanced_topics/#preprocessed-data-formats).
- `--zarr-chunks X Y Z` overrides the chunk shape. `--zarr-shards false` stores
  one file per chunk instead of one shard file per array.
- **Zarr chunk planning.** New configs have a `preprocessing.zarr` section with
  `chunks: "auto"`. `mist_preprocess --zarr` writes one representative case
  and times crop reads with 32, 64, 128 and 256 voxel chunks on the destination
  filesystem. Among layouts within 25% of the fastest, it picks the one that
  reads the least extra data, and saves the choice and measurements under
  `planning.storage`. URL stores use conservative chunks, configs without a
  `zarr` section keep the earlier layout (half the patch size, or 64 voxels per
  axis), and training never rechunks an existing store. See
  [Zarr configuration and planning](https://mist-medical.readthedocs.io/en/latest/zarr_planning/).
- **Loader worker planning.** New configs set
  `training.hardware.num_cpu_workers` to `"auto"`. With `--zarr` on a GPU, the
  first `mist_train` times real training steps with 4, 8 and 12 workers per GPU
  within the job's CPU and memory limits, and keeps the smallest count within 5%
  of the fastest. The choice is saved under `planning.data_loading` and reused
  while the hardware, store and model match, including on other nodes with the
  same GPU and limits. NumPy data, CPU-only runs and failed calibrations use up
  to 4 workers per GPU. `mist_train --num-cpu-workers N|auto` overrides the
  config.
- Zarr read settings under `training.hardware.zarr`: `read_threads`,
  `local_cache`, `max_open_files`, `index_cache_mb` and `prefetch_factor`.
- `mist_preprocess` records the format it wrote, and `mist_train` stops early
  with a clear error when `--numpy` is given a Zarr store or `--zarr` is given
  NumPy data.

### Fixed

- **Shifted predictions on the original image grid.** Restoring predictions
  could offset them after flips and resampling, even when the output headers
  matched the input. Predictions are now sampled on the original physical grid,
  including foreground crops and oblique orientations. Existing weights produce
  corrected predictions without retraining; recompute metrics from earlier
  versions. On KiTS this raised Dice by 5–6 points with the same weights; LiTS
  barely changed.
- **Validation no longer runs the GPU out of memory on large volumes.** The
  validation Dice is now computed in tiles on the CPU and summed over the whole
  volume, with the same formula.
- **Inference memory.** TTA and model averages stream on the CPU, GPU outputs
  are released before the next prediction, and if the full-volume softmax runs
  out of GPU memory it finishes on the CPU without rerunning the network.

### Changed

- **Faster validation without a validation split.** With `val_percent` 0,
  validation during training scores at most `max_val_cases` held-out cases (20
  for new configs, set with `--max-val-cases`), the same ones every time, and no
  longer runs on the last epoch, which `test_on_fold` repeats. On KiTS, with
  about 100 held-out cases per fold, each validation scores 20. The saved model
  and the final predictions don't change. Configs without `max_val_cases`
  validate every held-out case, as before.
- The docs and the heart and nnFoundation spleen demos use Zarr; the standalone
  data-format benchmark script is removed.

### Docker

- The image installs `mist-medical[zarr]` and checks that Zarr imports during
  the build.

## 3.0.1 — 2026-12-03

A patch release that fixes the experimental surface Dice dilation losses.

### Fixed

- The experimental `volumetric_sddl` and `vessel_sddl` losses dilated along
  swapped X and Y axes. Results change only for data whose X and Y spacing
  differ. Thanks to Chen-Yang Su (#133).

### Docker

- The Docker build retries the MIST install for up to 15 minutes while PyPI's
  index catches up with a new release.

## 3.0.0 — 2026-11-22

The first stable release of MIST 3.0. It contains everything in 3.0.0rc0 and
3.0.0rc1 below, with no code changes since 3.0.0rc1. See
[Upgrading to 3.0](https://mist-medical.readthedocs.io/en/latest/upgrading/).

## 3.0.0rc1 — 2026-11-22

The second release candidate for 3.0.0. It fixes the Docker image and adds a
plain pocket network.

### Added

- **`nnunet-plain-pocket`**: `nnunet-plain` with 32 filters in every stage,
  about 0.76M parameters at a 128³ patch against 31.2M. It differs from
  `nnunet-plain` only in width. `nnunet-pocket`, the residual pocket network,
  now has the clearer name `nnunet-res-pocket`; `nnunet-pocket` still builds the
  same network, and configurations and checkpoints under either name are
  interchangeable.

### Fixed

- **Docker image:** it installed the latest stable MIST (2.4.1) instead of the
  release it was named after; the publish workflow now pins the version, and the
  build checks it. The image also adds a C compiler, which `torch.compile` needs
  and which caused `Failed to find C compiler` at the start of training, and sets
  `USER` and `LOGNAME` so it runs under a numeric UID with no account in the
  image, and `TRITON_CACHE_DIR=/tmp/triton`, because Triton's default cache in
  the home folder isn't writable under such a UID.

## 3.0.0rc0 — 2026-11-16

MIST 3.0 removes NVIDIA DALI and makes MIST's own data loader the only one. It
also includes everything in 2.5.0rc0 (planning at training time, FP16, new
augmentation, `nnunet-plain`, probability resampling, and the rest below).
2.5.0 was never released as final: 2.5.0rc0, on PyPI as tag `v2.5.0-rc`, became
this release. See
[Upgrading to 3.0](https://mist-medical.readthedocs.io/en/latest/upgrading/).

**Inference on results folders from 2.x and 2.5.0rc0 keeps working.**
`mist_predict`, `test_on_fold`, and `mist_evaluate` read their `config.json`
and checkpoints as before. Predicted labels can differ slightly at boundaries
for folders from before 2.5.0, because predictions are now restored to the
original image by resampling probabilities instead of labels. `tests/compat`
checks this against results folders trained by 2.4.1 and 2.5.0rc0.

### Breaking

- **NVIDIA DALI is gone.** MIST's generic loader is the only data loader, on
  NVIDIA, AMD ROCm, and CPU machines. In benchmarks with BF16 it was faster than
  MIST's DALI pipeline, which reads whole volumes for each patch:
  - H100, full LiTS: 13 s per epoch against 67 s with DALI.
  - 2× A100, full LiTS: 24 s against 88 s. The generic loader scales 1.92x
    from 1 to 2 GPUs; DDP costs about 4% per step.
  - BraTS: a tie, 20 s against 21–22 s per epoch.
  - `/dev/shm` peaked at 1.3 GB.

  Results from 2.x keep working: `"data_loader": "dali"` in `config.json` now
  means the generic loader, with a warning, and `pip install
  "mist-medical[dali]"` or `[train]` still installs (both extras are empty and
  will be removed in 4.0).
- **Training results differ from 2.x** even with the same config: patch
  sampling, augmentation, the planned patch and batch size, the saved model, and
  the default precision all changed (see Changed below).
- New configs use **4 data loader workers per GPU** (`training.hardware.num_cpu_workers`)
  instead of 8. On 2× A100 with LiTS, 4 workers trained as fast as all cores (25
  against 24 s per epoch), the first epoch dropped from 87 to 40 s, and
  validation from 1:48 to 1:31. Existing configs keep their value.
- `training.dali_foreground_prob` is now `training.foreground_prob`. Configs that
  use the old name keep working.
- **`--results` and `--numpy` are required.** `mist_analyze`, `mist_preprocess`,
  `mist_train`, `mist_run_all`, and `mist_finalize` no longer default to
  `./results` and `./numpy`, and `mist_analyze` and `mist_run_all` also require
  `--data`. `mist_analyze` without `--results` used to crash with a `TypeError`.

### Removed

- `mist/data_loading/dali_loader.py`, `mist/data_loading/data_loading_utils.py`,
  and the `nvidia-dali-cuda120` dependency of the `[dali]` and `[train]` extras.
- The benchmark notebooks in `examples/` and the manual GPU checks in
  `tests/regression/gpu/`, including the planner's memory calibration. Git
  history keeps them. `examples/` keeps the MIST demos.

### Added

- **`resenc-pocket`**: the ResEnc UNet with 32 filters in every stage, as
  `nnunet-pocket` is to `nnunet-res`. It has the same stages and residual blocks
  as `resenc` and about 1.8M parameters at six stages. Encoder weights transfer
  between `resenc-pocket` models stage by stage; `resenc` checkpoints don't fit.
- **FP16 mixed precision.** `training.amp: "fp16"` trains in FP16 on any GPU,
  including those without BF16 hardware, such as the V100, T4, and Quadro RTX
  6000, and the automatic test can now choose it (see `training.amp` below). Training scales gradients, computes the
  loss in FP32, and saves the gradient scale in checkpoints. If FP16 keeps
  producing NaN or inf losses (20 steps in a row) or its gradient scale collapses,
  the rest of the fold trains in BF16 or FP32 with a warning. The optimizer keeps
  its usual epsilon. Plans estimate FP16's memory at 0.80 of FP32's activation
  memory, as measured on an A100, instead of BF16's 0.55. On a T4, FP16 trained
  `nnunet-plain` 3.5 to 4 times faster than FP32.
- **`nnunet-plain`** — a plain convolutional U-Net with two convolutions per
  stage, no depth limit, and downsampling of an axis only when its spacing is
  under twice the finest spacing among axes that can still be downsampled.
- **`nnunet-res`** — a clearer name for the residual network MIST has called
  `nnunet`.

- `training.compile` compiles the model with `torch.compile` during training. New
  configs turn it on; it stays off on CPUs and Windows, and configs from before this setting train as they did. In benchmarks
  without data loading on an A100, steps ran a median of 1.6 times faster with BF16
  and 1.25 times with FP32, after one to seven extra minutes per fold. Checkpoints
  keep the same weight names, so they work with or without it. Inference doesn't
  use it.
- `mist_train` warns about mistakes in `config.json`: keys MIST doesn't use, with
  the likely spelling, and values of the wrong type or range, such as
  `"compile": "false"`. These are only warnings, so existing configs still train.
- `training.validate_every` (and `--validate-every`) runs validation every N
  epochs instead of every epoch. Validation always runs on the last epoch. New
  configs use `25`, because validating whole cases every epoch can take much of
  the training time on large datasets. Configs without this setting validate
  every epoch, as they did before. With `val_percent` above 0, only validated
  epochs can be chosen as the best model.
- `mist_train` warns when PyTorch 2.9 runs with a cuDNN older than 9.15, as
  PyTorch 2.9's CUDA wheels do. That combination runs most 3D convolutions in
  BF16 and FP16 without cuDNN: on an H100, nnunet-plain trained about 3x slower
  in BF16 than in FP32, so the precision test kept FP32. After
  `pip install -U "nvidia-cudnn-cu12>=9.15"`, BF16 trained twice as fast as
  FP32 with half the memory. The warning prints that command.

### Changed

- The generic loader reads each training patch with one positioned read per
  position along the first axis, instead of copying it through a memory map of
  the file. On NFS, the memory map turned each LiTS-sized patch into tens of
  thousands of page faults, and training on two Quadro RTX 6000s took over 5
  seconds per step. On a local disk, reads take a few milliseconds longer per
  patch.
- New configs set `training.hardware.data_loader` to `"generic"`, and older
  configs that say `"auto"` get it too.
- **The patch and batch size are now chosen at the start of training,** from an
  estimate of the network's GPU memory, instead of at analysis from a fixed voxel
  budget. `mist_analyze` leaves both as `"auto"`, and the first `mist_train` plans
  them for its own GPU, network, and precision, then saves them to `config.json`.
  The search shrinks the axis taking up the most of the image until the network
  fits. The batch size stays at 2 unless the patch has reached
  the image size, and one global batch sees at most 5% of the dataset. New runs
  may get different patch and batch sizes than before; configs that already have
  values keep them.
- **Plans now use an 8 GiB memory budget by default,** set by the new
  `training.gpu_memory_budget_gb`. A patch fits if one sample has at most 560
  million activations per 8 GiB at a batch size of 2, whatever the GPU and
  precision. Planning for most of a 40 GB A100 gave LiTS a 256 × 224 × 224 patch,
  which ran out of memory in its first step; it now gets 128³ in BF16 or FP32. The
  plan must still fit in 90% of the GPU. Raise the budget to use more of a large GPU, or set it to `null` to plan for 90% of the GPU as before.
  Configs without the setting plan for 8 GiB; configs that already have a plan keep
  it.
- The planner's memory estimate is refitted to steady training memory measured on
  four GPUs, with separate values for SwinUNETR and Primus. Plans for U-Net and
  MedNeXt networks use up to about 1.4 times the voxels they did. Configs that
  already have a plan keep it. PrimusV2 with `amp` off can still exceed the estimate
  on the A100, L4, and RTX PRO 6000.
- **Target spacing has a new anisotropy rule.** The coarsest axis moves
  from its median to its 10th percentile only if its spacing is over 3 times the
  next coarsest axis and its median voxel count is under a third of the smallest
  other axis. It never goes finer than the next coarsest axis. Previously MIST
  compared spacing with the finest axis, ignored voxel counts, and had no lower
  limit. Some anisotropic datasets now get a coarser target spacing, and smaller
  preprocessed images, from `mist_analyze`; existing configs keep their values.
- `training.amp` now defaults to `"auto"`. On a GPU, the first `mist_train` times
  a few training steps, compiling the model if training will, and saves the
  choice. With BF16 hardware it times BF16 and FP32, and FP16 too unless BF16 is
  clearly faster; without it, FP32 and FP16. The default, BF16 or FP32, is kept
  unless another precision is at least 10% faster and needs no smaller a patch.
  An explicit `true`, `false`, or `"fp16"` skips the test.
- Later `mist_train` runs warn if the saved plan doesn't suit their GPU, and plan
  again if `--model` changes the network, keeping values set by hand.
- **Validation and inference predict up to 4 patches at once,** or fewer if the
  network wouldn't fit, instead of `2 × batch_size_per_gpu`. This changes
  predictions only by floating-point rounding. Validation now honors
  `inference.inferer.params.sw_batch_size`.
- **Inference recovers from running out of GPU memory** by halving its batch, then
  stitching on the CPU, and holds results for each test-time flip on the CPU until
  they're averaged.
- **Training augmentation has new transforms and defaults.** New
  transforms: rotation (±30° per axis, or ±180° in-plane for quasi-2D patches),
  scaling from 0.7 to 1.4 (replacing zoom, which only zoomed in), simulated low
  resolution, and gamma (including on the inverted image). Noise, blur,
  brightness, and flips use new probabilities and ranges, and contrast now
  scales about the mean instead of acting as a second brightness. Rotation and
  scaling resample a larger patch cropped around the same center (images and
  DTMs linearly, labels per class with an argmax), and apply to
  DTMs too (previously zoom was skipped when DTMs were used). Scaling keeps DTM
  distances valid: unnormalized DTMs are divided by the scale factor, and
  quasi-2D patches, which scale only in-plane, skip scaling when DTMs are used.
- Augmentation runs in PyTorch on each batch on the training device. The data
  loader only extracts patches.
- The generic loader's training workers now last the whole fold instead of
  restarting at every pass over the data and every epoch, and each worker
  remembers where each case's foreground is (up to 10,000 voxels per class)
  after scanning its label once. Patches that run past the image edge no longer
  read the whole case, and only their part inside the image is sent from the
  workers; the GPU adds the zero padding. Patches enlarged for spatial
  augmentation are often mostly padding on small images such as BraTS, so this
  sends much less data per batch.
- New config keys under `training.augmentation.transforms`: `rotation`,
  `scaling`, `low_resolution`, and `gamma`. Missing keys mean enabled, so older
  configs get the new transforms; their `zoom` key is read as `scaling`.
- **Predictions are restored to the original image space by resampling class
  probabilities, then taking the argmax.** Previously MIST
  took the argmax at the training spacing and resampled the labels. This helps
  most for small or thin structures when the original images are finer than
  the training spacing; along the low-resolution axis of anisotropic images
  both use nearest-neighbor interpolation, so nothing changes there. Classes
  are resampled one at a time, so memory doesn't grow with the number of
  classes. This applies to cross-validation predictions and to `mist_infer`,
  including for models trained with earlier versions.
- **Which model is saved to `models/` now depends on `val_percent`.** With the
  default `val_percent` of `0.0`, the saved model is the final-epoch model.
  Previously it was the model with the lowest loss on the held-out fold, which
  let the fold used for cross-validation choose its own model and made
  cross-validation results optimistic. With `val_percent` above `0.0`, the saved model is still the best one
  on the validation split carved from the training cases, now chosen by the
  validation loss smoothed with an exponential moving average (decay 0.9) so
  that one noisy epoch doesn't pick it. Cross-validation scores from a default
  run may come out slightly lower than in 2.4.0; that is the bias being removed.
- MIST warns when `val_percent` leaves fewer than 5 validation cases in a fold.
- `--resume` warns if `--val-percent` or `--validate-every` differ from the
  saved run.

- The Docker image installs cuDNN 9.15 or later. PyTorch 2.9's CUDA wheels come
  with cuDNN 9.10, which runs most 3D convolutions in BF16 and FP16 about 3x
  slower than FP32.

### Fixed

- Includes every fix in 2.4.1.
- **The generic loader no longer scans labels in every worker.** `mist_preprocess`
  saves each case's foreground locations in a new `foreground` folder, and the
  generic loader uses them. Training warns about data without them; run
  `mist_preprocess` again to save them.
- **`mist_run_all` passes all training flags on to training.** It used to
  accept `--val-percent`, `--validate-every`, `--pretrained-weights`,
  `--pretrained-config`, and `--input-channel-strategy` and then ignore them.
  It now rejects `--resume` with an error that points to `mist_train --resume`.

## 2.4.1 — 2026-11-09

Bug fixes only, backported from the 2.5.0 work.

### Fixed

- Multi-GPU training with `resenc` no longer crashes on the second step with
  "Expected to have finished reduction in the prior iteration" when the network
  has more decoder stages than it uses for deep supervision. Those segmentation
  layers are now frozen; they stay in the state dict, so checkpoints still load.
- Multi-GPU training now applies MIST's GPU math settings (cuDNN benchmark mode,
  fast matmul, and TF32 convolutions). They were only set in the parent process,
  so the spawned training processes ran with PyTorch's defaults. Multi-GPU speed
  and first-step memory may change.
- **Training on large images is much faster with DALI.** `mist_preprocess` saved
  labels in Fortran order, which made the DALI loader rearrange each whole label
  for every patch. On an A100 with LiTS-sized CT (about 512 × 512 × 480 voxels),
  this made DALI wait about 1.9 seconds per training step for data. Labels are
  now saved in C order. Data preprocessed the old way still trains, with a
  warning; run `mist_preprocess` again to speed it up.
- `mist_analyze` computes `median_resampled_image_size` in the target spacing's
  axis order. For images whose axes aren't stored in RAI order, the estimate,
  and with it the memory warning and the patch size, came out wrong.
- The generic loader's validation and test loaders no longer fill shared memory
  (`/dev/shm`). Their workers started when the fold began and each read whole
  volumes ahead, holding them until validation ran: about 10 GiB per GPU for
  LiTS, enough to crash a 2-GPU run in a container with a 10 GiB `/dev/shm`. They
  now start at the first batch, stop after each pass, and use at most 2 workers,
  each reading one volume ahead. This affects ROCm, CPU, and NVIDIA runs that
  use `"data_loader": "generic"`; DALI is the NVIDIA default.
- The transfer summary printed at the start of training no longer double-counts
  parameters registered under two names (e.g., `resenc`'s convolutions), which
  made nnFoundationCNN report about 180.6M loaded parameters instead of about
  90.3M. Only the printout was affected.

## 2.4.0 — 2026-11-02

### Added

- **ResEnc UNet** (`resenc`) — nnU-Net's Residual Encoder UNet (Isensee et al.,
  2024), with MIST's adaptive topology. Encoder weights are compatible with
  nnU-Net and nnssl checkpoints, including nnFoundationCNN.
- **Primus and PrimusV2** (`primus-medium`, `primus-large`, `primusv2-small`,
  `primusv2-base`, `primusv2-medium`, `primusv2-large`) — the
  transformer-centric architectures from Wald et al. (2025), plus `primus-x`,
  the 40-layer encoder of nnFoundationViT. Encoder weights are compatible with
  nnU-Net and nnssl checkpoints, and a learned position embedding pretrained at
  another patch size is resized automatically.
- **Checkpoints from other frameworks** — `--pretrained-weights` unwraps state
  dicts nested under `state_dict`, `model_state_dict`, `network_weights`, or
  `model`, so checkpoints from PyTorch Lightning, nnU-Net, and nnssl load
  directly.

- **Fine-tuning notebook** — the
  [nnFoundation fine-tuning notebook](https://colab.research.google.com/github/mist-medical/MIST/blob/main/examples/mist_nnfoundation_spleen_demo.ipynb)
  fine-tunes nnFoundationCNN on spleen CT in Colab.

### Changed

- Transfer learning is no longer marked experimental in the documentation.
- Transfer learning now raises an error if no encoder weights transfer, and
  warns if fewer than half do, instead of silently training from random
  initialization.
- Transfer learning also warns when the checkpoint's encoder is larger than the
  model's (e.g., nnFoundationViT loaded into `primus-large` instead of
  `primus-x`), since only part of it is used.
- For `resenc`, a patch size or spacing mismatch with `--pretrained-config` is a
  warning rather than an error, since shared stages still transfer exactly.
- `--pretrained-config` accepts MISFIT pretraining configs: a null
  `target_spacing` (pretrained without resampling) or a missing `spatial_config`
  warns that spacing can't be checked instead of failing.

### Removed

- The experimental `mist_analyze --data-dump` option (`data_dump.json` and
  `data_dump.md`). Dataset summaries for LLM-assisted configuration will live in
  a separate tool.

### Fixed

- Documentation: `--pretrained-config` is optional, not required.

## 2.3.0 — 2026-10-03

First stable release. No functional changes from 2.3.0-rc.

## 2.3.0-rc — 2026-09-07

### Added

- **CPU and AMD ROCm training** — the full pipeline, `mist_train` included, runs
  on CPU-only machines and AMD ROCm GPUs through a generic, pure-PyTorch data
  loader. The data loader and communication backend (`nccl`/RCCL or `gloo`) are
  detected automatically and saved to `config.json`.
- **`mist_finalize`** — supports one-fold-per-node training: after every
  per-fold job finishes, it aggregates out-of-fold predictions into
  `results.csv` and runs test-set inference. Safe to re-run.
- **Probability-level ensembling** — `mist_predict --output-probs` saves softmax
  probabilities, and `mist_ensemble --input-type probabilities` averages them
  before a single argmax.
- **Parallel ensembling** — `mist_ensemble --num-workers-ensemble`.

### Changed

- The `train` install extra is now `dali`; `[train]` remains as an alias.
- BF16 AMP is enabled only on hardware with BF16 matrix acceleration (NVIDIA
  Ampere and later, AMD CDNA and RDNA3 and later); other hardware falls back to
  float32 with a warning.

### Removed

- The ANTs (`antspyx`) dependency. Image I/O, preprocessing, postprocessing,
  evaluation, analysis, and inference run entirely on SimpleITK.

## 2.0.2-rc — 2026-07-09

### Added

- **Interactive Colab demo** — the
  [heart segmentation notebook](https://colab.research.google.com/github/mist-medical/MIST/blob/main/examples/mist_heart_demo.ipynb)
  runs the full pipeline on a free Colab GPU.
- AMP auto-detection and a training summary at the start of `mist_train`.

### Fixed

- `sw_batch_size` handling in sliding-window inference.

## 2.0.1-rc — 2026-06-12

### Added

- **`mist_ensemble`** — combines predictions from separately trained models by
  STAPLE (default) or majority vote.
- `mist_rank --significance-csv` for pairwise Wilcoxon significance testing.
- A tunable `sw_batch_size` for sliding-window inference.
- An official Docker image, `mistmedical/mist` (CUDA 12.8; NVIDIA driver ≥
  525.x).

### Changed

- BF16 automatic mixed precision replaces FP16 in training and inference.

### Fixed

- Lower peak memory use across the inference stack.

## 2.0.0-rc — 2026-05-07

### Added

- **`mist_rank`** — BraTS-style multi-strategy ranking of evaluation results.
- A structured postprocessing transform registry with `describe_transforms`.
- **Transfer learning** — `--pretrained-weights` and `mist_average_weights`.
- **Resume training** — `--resume`, with atomic checkpointing.
- **CPU inference** — `mist_predict` runs without an NVIDIA GPU.
- GPU-aware automatic patch size selection.

### Changed

- AdamW and gradient clipping are the defaults; the clipping threshold is set by
  `grad_clip_norm` in `config.json`.
- The codebase uses `pathlib` and modern type hints throughout.

## Earlier releases

Beta releases from 0.0.1-beta (October 2024) through 1.0.1-beta (February 2026)
are listed on the
[GitHub releases page](https://github.com/mist-medical/MIST/releases). They
include the MedNeXt models (`mednext-small`, `mednext-base`, `mednext-medium`,
`mednext-large`), added in 0.1.5-beta.
