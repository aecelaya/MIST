# LiTS multiclass octree experiment

This branch integrates the entropy octree model into MIST's normal patch
training, augmentation, deep supervision, checkpointing, sliding-window
inference and evaluation. No external `atr` package is required.

Use **full-volume CT**, with labels **0 background, 1 liver, 2 tumor**.
Evaluation reports liver union `[1, 2]` and tumor `[2]`. Reuse compatible MIST
preprocessing and the existing five-fold assignments, training only fold 0.
There are no oracle liver crops or masks in this experiment.

The reference is `octree-adaptive`: cells of edge 16, 8 and 4 voxels, embedding
dimension 256, eight attention heads, eight blocks in the initial encoder and
eight shared blocks for the later passes. Earlier passes receive MIST deep
supervision on their class logits. Marking uses **mean softmax entropy over all
classes** (nats), 25% top-k marking at inference and a uniformly sampled 5–60%
fraction per pass in training. Merging uses entropy below 0.01 nats. The
foreground band defaults to disabled: confident liver tissue should not
automatically outrank uncertain liver/tumor boundaries. These settings are
configurable in `model.params`.

The control is `octree-uniform-fine`: one pass over a regular 4-voxel grid,
using the same initial encoder and voxel decoder. It has fewer parameters
because it does not use the later-pass encoder or auxiliary class head.
`uniform_level` can select another uniform resolution when needed.

Use a fixed patch `[128, 128, 128]`, batch size 2 and BF16 on an A100 for the
first comparison. Keep the split, seed, Dice+CE loss, optimizer, augmentation,
learning-rate schedule, inference/TTA and training updates matched. The full
MIST schedule is **1000 epochs × 250 updates**, with 20 warmup epochs and
validation every 25 epochs on the same capped held-out subset. With
`val_percent=0`, final-epoch weights are evaluated on all 27 held-out cases.
This is a single-fold experiment, not five-fold cross-validation performance.

Set `training.compile=false` for both models. Dynamic mesh operations run
eagerly; the trainer and precision profiler guard against compiling this model.
MIST's default activation planner uses a static full-grid estimate for these
architectures. It estimates memory, not attention runtime; fixed patch/batch
sizes are recommended, especially when overriding model parameters. The default
planner divisor is 16. Actual GPU memory is measured in the smoke run.

Training-only sample-weighted mesh statistics are saved to TensorBoard and
`logs/model_stats_fold_0.jsonl`. `tokens` sums real tokens across **all** passes;
`leaves` counts final leaves. `padded_tokens` includes sequence padding, and
`attention_pairs` sums squared padded sequence lengths as a cost proxy.
Statistics are rank-zero means for multi-GPU runs. `last_levels` exposes the
final mesh on its current device for visualization.

`prepare.py` copies a reference analysis config, split CSV and bounding boxes
into fresh adaptive/control result folders, normalizing the raw data paths. It
checks all case metadata and records preprocessing and split provenance.
`run.py --smoke` performs three real MIST updates, reloads each checkpoint and
checks sliding-window prediction. `run.py` runs normal `mist_train`, then
evaluates only the fold-0 predictions and checks complete prediction coverage.
Single-fold `mist_train` defers five-fold finalization; this experiment writes
its own `fold_0_results.csv` through MIST's evaluator.

```bash
python experiments/lits_octree/prepare.py --data-root /path/to/lits \
  --reference-results /path/to/compatible/results --output /path/to/new/run
docker build -f experiments/lits_octree/Dockerfile -t IMAGE .
python experiments/lits_octree/run.py --results /path/to/new/run/adaptive \
  --zarr /path/to/lits/lits.zarr
```

Source provenance: ported from the user's local `adaptive-token-refinement`
entropy baseline, source commit `8370cab721b8c81d53079afd3d1cb47067dc180d`,
including the frozen working-tree snapshot used for LiTS at
`20261221T215534Z/build/atr/{octree,model}.py`. Learned indicator heads and
supervised full-fine training mixtures are outside this experiment.
