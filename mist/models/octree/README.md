# Octree segmentation models

`octree-adaptive` and `octree-uniform-fine` use the same small residual CNN
tokenizer, transformer building blocks and full-resolution decoder. Both
support any number of mutually exclusive classes, including background,
through `out_channels`.

The default cell hierarchy is **32³ → 16³ → 8³**. Uniform-fine uses one pass
with all 8³ cells: **4,096 attention tokens per 128³ window**. Adaptive mode
starts with 32³ cells, then refines and merges leaves using multiclass entropy
or the opt-in learned split/merge indicator.

## Shared image features

The CNN starts with a 16-channel residual stem and progressively downsamples
with small, overlapping 3³ convolutions. Channel widths increase to at most
128. Each requested cell size has its own 1³ projection into the transformer
feature dimension. Channel normalization works even on a coarsest grid of 1³,
which occurs in small windows.

Scale-specific token projections normalize their channel vectors without a
learned scale factor. Image features combined with a level embedding are
normalized again before entering the transformer. In adaptive mode, pooled
previous-pass features are normalized, projected and normalized before a
bounded, learned gate adds them to the fresh image features. The gate starts
at 0.1 for each level. This controls relative feature magnitudes across scales.

Image features are computed **once per window** and reused by every refinement
pass. Leaves gather from the feature map for their own cell size. The cache is
local to the forward call, so neither image features nor their gradient graphs
persist into another window or batch.

Uniform-fine requests only the 8³ feature map. It uses exactly the same stem,
downsampling stages and projection for that scale as adaptive mode. Deeper CNN
stages, other scale projections and parent conditioning are unused and frozen
in uniform mode. These tensors retain matching state-dict keys for transfer.

The dense CNN adds computation independent of the attention token count.
Compare runtime and memory as well as tokens. MIST's static memory-estimation
path includes the CNN once and the selected transformer passes.

## Execution and compilation

The known initial regular grid uses ordered dense features directly. Later
passes extract all levels' leaf indices with one packed `nonzero` and transfer
their sample counts together. Image, parent and position gathers reuse those
indices, as does marking, including its existing ordering for tied scores.

During inference, an integer lookup maps finest cells to their owning tokens,
then gathers the feature grid once. Training retains differentiable indexed
scatter and expansion. Both paths produce the original contiguous decoder
input layout. Rotary angles are cast once per pass, and query/key rotations
share one operation on their existing packed tensor view.

Split, merge, balance and final leaf counters transfer together after the last
pass. For the default three-level hierarchy, balancing needs only one update:
only level 0 can violate the 2:1 rule, and splitting it creates level 1. Deeper
hierarchies retain iterative balancing. Refinement rules, transformer pass
counts, checkpoint tensors and the training objective are unchanged.

With `training.compile=true`, MIST compiles only the CNN tokenizer and decoder.
Mesh extraction, marking, balancing and variable-length transformer passes stay
eager. Precision calibration uses this same compilation path. Configs with
`compile=false` remain eager. Compilation has a startup cost and should be
measured on the target GPU and precision.

For inference, compilation is explicit: after loading the model onto its
device and calling `eval()`, call `model.compile()` before the first forward.
This compiles the same two components in place, preserving state-dict keys.
Floating-point fusion can slightly change logits, so compare refinement maps
and segmentation as well as runtime when validating a compiled checkpoint.

The implementation-overhead comparison on an A100 with BF16 and final
120-epoch LiTS fold-0 checkpoints used the same static compilation for both
versions. Across 36 windows and three interleaved rounds, adaptive median
latency fell from 23.35 to 20.51 ms/window at batch 1 and from 17.32 to
14.64 ms/window at batch 4. Uniform batch-4 latency fell from 10.13 to
9.77 ms/window. Logits and meshes matched exactly at batches 1–4; full-volume
probabilities also matched for three held-out cases. Their adaptive total
without TTA at batch 4 fell from 22.24 to 19.37 seconds; optimized uniform
took 15.36 seconds. Full-volume timings have one pair per case and exclude
native-space restoration. Fewer adaptive tokens still do not yield lower
latency than uniform in this comparison.

### Optional CUDA replay

After loading weights, selecting the device and calling `eval()`, inference
callers can enable `model.enable_cuda_graphs(max_graphs=4)`. This captures only
the initial transformer pass for each exact input shape and precision. Later
refinement passes remain eager; no tokens are added, reordered or bucketed.
The CNN and decoder can still use `model.compile()` independently.

Run inference with gradients disabled, for example inside
`torch.inference_mode()`. The first call for each signature warms and captures
the encoder, so measure capture separately from steady inference. At most
`max_graphs` captures are retained; further signatures use eager execution.
Graphs own input/output buffers and add GPU memory use. Returned features are
copied so a later replay cannot overwrite a previous prediction.

Training, CPU execution and refinement passes use the original encoder.
Loading weights, changing device/dtype or entering training clears captures.
Call `model.disable_cuda_graphs()` to release the cache. Re-enable after
directly modifying parameters or GPU math settings. Captures disable the
autocast weight cache so they do not reference temporary mixed-precision
weight copies after the caller's autocast context ends.

In a separate matched A100/BF16 run with the same 36 windows and three paired
rounds, adaptive median latency fell from 27.11 to 15.41 ms/window at batch 1,
23.36 to 20.61 at batch 2, and 14.64 to 14.12 at batch 4. Uniform with replay
took 14.93 and 9.67 ms/window at batches 1 and 4. All checked logits, meshes,
diagnostics and three full-volume probability outputs matched exactly.
Initial-pass replay helps most at small batches; the remaining adaptive
refinement passes still limit batched throughput. Compare within each matched
run because CPU dispatch timing varies across runs and hosts.

## Learned split and merge indicator

Set `indicator="learned"` on `octree-adaptive` to use two policy heads on the
shared CNN pyramid. The CNN runs once per window, and the policy's image
projections are cached for that forward. Each decision also uses the current
transformer feature grid, cell level and pass index. The merge head sees the
mean and channel range over all eight siblings. It scores their parent group,
rather than deciding independently for each child.

Split probabilities feed the existing top-k or Dörfler marking rule. A merge
requires eight actual sibling leaves, merge probability at least
`learned_merge_threshold` (default 0.9), parent split probability below 0.5,
and no foreground safety band. Balancing remains unchanged. In learned mode,
`merge_tol` is unused; set `learned_merge_threshold=None` to disable merging.
The nominal marking budget is unchanged, but balancing and merging can change
the resulting token count, which must be measured for comparisons.

The heads have supervised losses during training. By default,
`indicator_focus_classes=None` selects every nonzero internal class index:
`[1, 2]` for LiTS, or `[1, ..., n_classes - 1]` generally. Split targets identify
any focused foreground presence or classification error, including confident
false positives. Explicit lists override this default; `[2]` focuses on tumor
alone in LiTS. An explicit empty list `[]` instead uses mixed ground-truth
labels and current classification errors without a class focus.
Max pooling preserves even a single focus-class voxel. Merge
targets remain conservative for **all** classes: the whole parent voxel block
must be homogeneous and correctly predicted, with no focus-class presence.
Prediction-derived targets are detached.

Only current active leaves and eligible sibling groups contribute. Binary
cross-entropy averages positive and negative cell losses equally when both
are present. MIST adds
`indicator_loss_weight * (split_loss + indicator_merge_loss_weight * merge_loss) / (1 + indicator_merge_loss_weight)`
to the existing segmentation/deep-supervision loss. Defaults are 0.1 and 1.0.
The epoch model-statistics log includes `indicator_split_loss` and
`indicator_merge_loss`. Both `Patch3DTrainer` and precision calibration include
the policy backward pass automatically.

Labels are supplied to the loss after forward, never to the CNN, policy heads,
or inference. Standalone training loops must add
`model.compute_auxiliary_loss(output, labels)` when it returns a loss. Policy
logits and masks are returned in `output["auxiliary_supervision"]` only during
learned-policy training. Evaluation returns the ordinary segmentation tensor.

`indicator_width` controls the small policy heads (default 32).
`indicator_detach_features=True` trains the heads while stopping their loss
gradients into both the CNN and current transformer state. This supports a
comparison of shared versus detached feature learning. Setting
`indicator_merge_loss_weight=0` gives a split-only loss; disable learned merging
as well for a split-only experiment.

Entropy remains the default, so existing checkpoints retain their original
keys and behavior. Learned mode introduces new weights that need training;
it cannot be enabled on an old checkpoint as an inference-only switch.
Uniform-fine retains its fixed mesh and ignores the learned-policy option.
The policies are octree-specific and add no global configuration or inference
CUDA Graph setting.

## Configuration

Both registered models accept the same tokenizer parameters:

- `tokenizer_width`: CNN stem width, default 16.
- `parent_gate_init`: initial CNN parent residual gate in `[0, 1)`, default 0.1.
- `coarse`, `levels`: default 32 and 3; their cell sizes determine the pyramid
  outputs and finest decoder resolution.

Use the same width, hierarchy, transformer dimensions and input channels for
an adaptive/uniform comparison. The tokenizer accepts no dataset-specific
labels, crop rules or masks. The auxiliary-loss contract is the existing MIST
deep-supervision contract; this tokenizer change does not alter that objective.
