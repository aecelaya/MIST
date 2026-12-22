# Octree segmentation models

`octree-adaptive` and `octree-uniform-fine` use the same small residual CNN
tokenizer, transformer building blocks and full-resolution decoder. Both
support any number of mutually exclusive classes, including background,
through `out_channels`.

The default cell hierarchy is **32³ → 16³ → 8³**. Uniform-fine uses one pass
with all 8³ cells: **4,096 attention tokens per 128³ window**. Adaptive mode
starts with 32³ cells, then refines and merges leaves using multiclass entropy.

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

## Configuration

Both registered models accept the same tokenizer parameters:

- `tokenizer`: `"cnn"` by default; `"linear"` selects the original raw-patch model.
- `tokenizer_width`: CNN stem width, default 16.
- `parent_gate_init`: initial CNN parent residual gate in `[0, 1)`, default 0.1.
- `coarse`, `levels`: default 32 and 3; their cell sizes determine the pyramid
  outputs and finest decoder resolution.

Use the same width, hierarchy, transformer dimensions and input channels for
an adaptive/uniform comparison. The tokenizer accepts no dataset-specific
labels, crop rules or masks. The auxiliary-loss contract is the existing MIST
deep-supervision contract; this tokenizer change does not alter that objective.

## Original checkpoints

Original raw-patch checkpoints require `tokenizer="linear"` and their saved
cell hierarchy, commonly 16³ → 8³ → 4³. This mode retains the original parameter
names and parent-feature behavior. MIST's inference model loader recognizes
original `embeds.*` weights when an old configuration has no tokenizer field.
For direct model construction or resuming an original training checkpoint,
explicitly set `tokenizer="linear"` in its configuration.

CNN and raw-patch tokenizers have different parameters; full checkpoints are
not interchangeable. Changing an old checkpoint's cell sizes also changes
the embeddings and decoder and is not a valid way to evaluate a new hierarchy.
