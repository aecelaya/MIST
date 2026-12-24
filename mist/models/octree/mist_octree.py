"""Multi-level octree tokens: cells split and merge over repeated passes.

The window is covered by a forest of octrees. Level 0 cells have edge
`coarse`; each level halves the edge, down to level `levels - 1`. The leaves
are the tokens. The mesh is stored as a level map on the finest grid: each
finest cell holds the level of the leaf that covers it. Splitting, merging
and 2:1 balance are then pooling and upsampling operations on that map.
The default hierarchy uses cell edges of 32, 16, and 8 voxels. A uniform
finest-level mesh therefore has 4,096 tokens in a 128-cubed window.
Both modes use the same small residual CNN feature pyramid and normalized
scale-specific projections. The CNN runs once per window; successive mesh
passes gather their leaf features from its cached maps.

Adaptive mode is the AMR loop, one transformer pass per iteration:

    solve    run the transformer on the current leaves and decode
    estimate entropy or learned split/merge probabilities, plus a safety band
    mark     top-k fraction or Dörfler set of the refinable leaves
    refine   marked leaves split into their 8 children
    coarsen  8 sibling leaves merge into their parent when all are confident
    balance  split leaves until neighbors differ by at most one level

It starts from all level-0 cells and stops after `levels` passes or when the
mesh stops changing. By default the indicator comes from a cheap head on the
finest-cell grid (indicator="cells"), so the full-resolution decoder runs
once, after the last pass; indicator="decoder" decodes every pass instead. Each pass after the first conditions its tokens on the
previous pass's features, averaged over the new leaf (so a child inherits its
parent's features and a merged parent the mean of its children's).

Uniform mode is one pass with every cell at `uniform_level`, the baseline.
"""

from __future__ import annotations

import math
import random
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from mist.models.base_model import MISTModel
from mist.models.octree.layers import Decoder, Rotary3D, TransformerBlock, cell_centers
from mist.models.octree.learned_indicator import LearnedIndicator, indicator_losses
from mist.models.octree.tokenizer import CNNTokenizer

MODES = ("uniform", "adaptive")
MARKING = ("topk", "dorfler")
INDICATORS = ("cells", "decoder", "learned")


class _TokenLayout(NamedTuple):
    """Leaf indices and counts retained on both sides of the device boundary."""

    entries: list[tuple[torch.Tensor, list[int]] | None]
    counts: torch.Tensor


def upsample(t: torch.Tensor, factor: int) -> torch.Tensor:
    """Repeat each entry of the last three dims `factor` times along each."""
    if factor == 1:
        return t
    return (
        t.repeat_interleave(factor, -3).repeat_interleave(factor, -2).repeat_interleave(factor, -1)
    )


def _pool(t: torch.Tensor, k: int, kind: str) -> torch.Tensor:
    """Average or max pool a (B, C, X, Y, Z) map in k^3 blocks."""
    if k == 1:
        return t
    return F.avg_pool3d(t, k) if kind == "avg" else F.max_pool3d(t, k)


class OctreeMesh:
    """Leaves of a forest of octrees, as a level map (B, X, Y, Z) on the finest grid."""

    def __init__(self, levels: torch.Tensor, n_levels: int):
        self.levels = levels
        self.n_levels = n_levels
        # Only forward's known initial full grid supplies this hint. Any mesh
        # mutation invalidates it; arbitrary externally constructed meshes do
        # not use the regular-grid shortcut.
        self._uniform_level: int | None = None
        self._token_layout: int | _TokenLayout | None = None

    def block(self, level: int) -> int:
        """Edge of a level's cell, in finest cells."""
        return 2 ** (self.n_levels - 1 - level)

    def leaves(self, level: int) -> torch.Tensor:
        """(B, grid of `level`) bool: which cells of that level are leaves.

        A cell is a leaf exactly when its first finest cell carries its level,
        since every leaf's finest cells all carry the leaf's level.
        """
        b = self.block(level)
        return self.levels[:, ::b, ::b, ::b] == level

    def count(self) -> torch.Tensor:
        """(B,) number of leaves."""
        return sum(self.leaves(level).flatten(1).sum(1) for level in range(self.n_levels))

    def refine(self, marks: Sequence[torch.Tensor | None]) -> None:
        """Split the marked leaves; marks[l] is (B, grid of l) bool."""
        self._uniform_level = None
        self._token_layout = None
        add = torch.zeros_like(self.levels)
        for level, m in enumerate(marks[: self.n_levels - 1]):
            if m is not None:
                add += upsample((m & self.leaves(level)).long(), self.block(level))
        self.levels = self.levels + add

    def coarsen(self, flags: Sequence[torch.Tensor | None]) -> None:
        """Merge each group of 8 sibling leaves that are all flagged into their parent."""
        self._uniform_level = None
        self._token_layout = None
        sub = torch.zeros_like(self.levels)
        for level in range(1, self.n_levels):
            f = flags[level]
            if f is None:
                continue
            ok = (f & self.leaves(level)).float()[:, None]
            group = -F.max_pool3d(-ok, 2)[:, 0]  # 1 where all 8 siblings qualify
            sub += upsample(group.long(), self.block(level - 1))
        self.levels = self.levels - sub

    def balance(self) -> int:
        """Split leaves until neighbors (faces, edges, corners) differ by at most one level.

        Returns the number of leaves split.
        """
        return int(self.balance_tensor())

    def balance_tensor(self) -> torch.Tensor:
        """The same balance update with its split counter kept on the device.

        With at most three levels, only level-0 leaves can violate balance.
        Splitting them creates level 1, never a new level 2, so one update is
        sufficient. Deeper hierarchies retain the iterative balance algorithm.
        """
        self._uniform_level = None
        self._token_layout = None
        split = self.levels.new_zeros(())
        if self.n_levels <= 2:
            return split
        if self.n_levels == 3:
            neighbor_max = F.max_pool3d(self.levels.float()[:, None], 3, 1, 1)[:, 0]
            need = neighbor_max - 1 > self.levels
            block = self.block(0)
            leaves = _pool(need.float()[:, None], block, "max")[:, 0] > 0
            self.levels = self.levels + upsample(leaves.long(), block) * self.levels.eq(0)
            return leaves.sum()
        while True:
            neighbor_max = F.max_pool3d(self.levels.float()[:, None], 3, 1, 1)[:, 0]
            need = neighbor_max - 1 > self.levels
            if not need.any():
                return split
            add = torch.zeros_like(self.levels)
            for level in range(self.n_levels - 1):
                b = self.block(level)
                at = self.levels == level
                m = need & at
                if not m.any():
                    continue
                leaf = _pool(m.float()[:, None], b, "max")[:, 0] > 0
                split += leaf.sum()
                add += upsample(leaf.long(), b) * at
            self.levels = self.levels + add

    def is_balanced(self) -> bool:
        neighbor_max = F.max_pool3d(self.levels.float()[:, None], 3, 1, 1)[:, 0]
        return not bool((neighbor_max - 1 > self.levels).any())


class OctreeTokenViT(MISTModel):
    """ViT over the leaves of an adaptively refined and coarsened octree.

    Args:
        in_channels, n_classes: Image channels; classes, background included.
        patch_size: Window, divisible by `coarse`.
        coarse: Level-0 cell edge, default 32 voxels. Level l has edge coarse / 2**l.
        levels: Number of levels; the finest edge is coarse / 2**(levels - 1).
        dim, depth, heads: Transformer size.
        mode: "uniform" (one pass, every cell at `uniform_level`, default the
            finest) or "adaptive".
        marking: "topk" (split a fraction `refine_frac` of the refinable
            leaves each pass) or "dorfler" (the smallest set holding a
            fraction `theta` of their total indicator).
        train_frac_range: In training with top-k marking, sample the fraction
            per pass from this range, so the budget can change at inference.
        band_eps: Leaves whose foreground probability exceeds this, dilated
            by one cell of their level, are split first and never merged.
            None turns the band off.
        merge_tol: Sibling leaves whose mean entropy is below this (in nats)
            all merge into their parent. None turns merging off.
        share_refine_weights: If False, passes after the first use their own
            transformer layers.
        indicator: "cells" (entropy from the cheap cell head), "decoder"
            (entropy from full voxel predictions), or "learned" (split/merge
            heads on cached CNN features and the current transformer state).
        tokenizer_width: Width of the CNN stem; subsequent stages grow to
            at most eight times this width. Default 16.
        parent_gate_init: Initial bounded parent residual contribution for
            the CNN tokenizer, in [0, 1). Default 0.1.
        indicator_width: Learned-policy hidden width, default 32.
        indicator_loss_weight: Weight of the normalized policy loss, default 0.1.
        indicator_merge_loss_weight: Merge/split relative loss weight, default 1.
        indicator_focus_classes: Foreground class indices to prioritize in split
            targets; None selects all nonzero classes, [] uses geometry/errors
            without class focus. Merging still protects every class.
        indicator_detach_features: Stop policy-loss gradients into shared CNN
            and transformer features while training the heads themselves.
        learned_merge_threshold: Minimum merge probability, default 0.9;
            None disables learned merging. merge_tol applies only to entropy.

    Set `profile = True` to record per-stage milliseconds in last_stats["ms"]
    (synchronizes the GPU between stages, so only for measurement).
    """

    def __init__(
        self,
        in_channels: int = 1,
        n_classes: int = 2,
        patch_size: Sequence[int] = (128, 128, 128),
        coarse: int = 32,
        levels: int = 3,
        dim: int = 256,
        depth: int = 8,
        heads: int = 8,
        mode: str = "adaptive",
        uniform_level: int | None = None,
        marking: str = "topk",
        refine_frac: float = 0.25,
        theta: float = 0.6,
        train_frac_range: tuple[float, float] | None = (0.05, 0.6),
        band_eps: float | None = None,
        merge_tol: float | None = 0.01,
        share_refine_weights: bool = False,
        indicator: str = "cells",
        tokenizer_width: int = 16,
        parent_gate_init: float = 0.1,
        indicator_width: int = 32,
        indicator_loss_weight: float = 0.1,
        indicator_merge_loss_weight: float = 1.0,
        indicator_focus_classes: Sequence[int] | None = None,
        indicator_detach_features: bool = False,
        learned_merge_threshold: float | None = 0.9,
    ):
        super().__init__()
        if levels < 1 or not isinstance(coarse, int) or coarse < 2:
            raise ValueError("levels must be positive and coarse must be an integer >= 2.")
        if dim % heads or dim // heads < 6 or depth < 1:
            raise ValueError(
                "dim must be divisible by heads, with head dimension >= 6 and depth >= 1."
            )
        if marking not in MARKING:
            raise ValueError(f"Unknown marking '{marking}'. Choose from {MARKING}.")
        if n_classes < 2 or len(patch_size) != 3 or any(p <= 0 for p in patch_size):
            raise ValueError("At least two classes and three positive patch axes are required.")
        if not 0 <= refine_frac <= 1 or not 0 < theta <= 1:
            raise ValueError("refine_frac must be in [0, 1] and theta in (0, 1].")
        if (
            train_frac_range is not None
            and not 0 <= train_frac_range[0] <= train_frac_range[1] <= 1
        ):
            raise ValueError("train_frac_range must be an ordered pair in [0, 1].")
        if band_eps is not None and not 0 <= band_eps <= 1:
            raise ValueError("band_eps must be in [0, 1] or None.")
        if merge_tol is not None and merge_tol < 0:
            raise ValueError("merge_tol must be nonnegative (entropy in nats) or None.")
        if indicator not in INDICATORS:
            raise ValueError(f"Unknown indicator '{indicator}'. Choose from {INDICATORS}.")
        if not isinstance(indicator_width, int) or indicator_width < 2:
            raise ValueError("indicator_width must be an integer >= 2.")
        if any(not math.isfinite(w) or w < 0 for w in
               [indicator_loss_weight, indicator_merge_loss_weight]):
            raise ValueError("Indicator loss weights must be finite and nonnegative.")
        focus_classes = (
            tuple(range(1, n_classes))
            if indicator_focus_classes is None else tuple(indicator_focus_classes)
        )
        if len(set(focus_classes)) != len(focus_classes) or any(
            not isinstance(c, int) or not 0 < c < n_classes for c in focus_classes
        ):
            raise ValueError("indicator_focus_classes must contain distinct foreground class indices.")
        if learned_merge_threshold is not None and not 0 <= learned_merge_threshold <= 1:
            raise ValueError("learned_merge_threshold must be in [0, 1] or None.")
        if not 0 <= parent_gate_init < 1:
            raise ValueError("parent_gate_init must be in [0, 1).")
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {MODES}.")
        finest = coarse // 2 ** (levels - 1)
        if finest < 2 or finest * 2 ** (levels - 1) != coarse or finest & (finest - 1):
            raise ValueError(
                f"coarse={coarse} with {levels} levels must give a power-of-two finest cell >= 2."
            )
        if any(p % coarse for p in patch_size):
            raise ValueError(f"patch_size {tuple(patch_size)} must be divisible by {coarse}.")
        self.patch_size = tuple(patch_size)
        self.n_levels = levels
        self.sizes = [coarse // 2**level for level in range(levels)]
        self.grids = [tuple(p // s for p in patch_size) for s in self.sizes]
        self.mode = mode
        self.uniform_level = levels - 1 if uniform_level is None else uniform_level
        if not 0 <= self.uniform_level < levels:
            raise ValueError("uniform_level must index one of the octree levels.")
        self.marking = marking
        self.refine_frac = refine_frac
        self.theta = theta
        self.train_frac_range = train_frac_range
        self.band_eps = band_eps
        self.merge_tol = merge_tol
        self.indicator = indicator
        self.indicator_loss_weight = indicator_loss_weight
        self.indicator_merge_loss_weight = indicator_merge_loss_weight
        self.indicator_focus_classes = focus_classes
        self.learned_merge_threshold = learned_merge_threshold
        self.profile = False
        self._encoder_graphs = None

        self.tokenizer = CNNTokenizer(in_channels, dim, self.sizes, tokenizer_width)
        self.level_embed = nn.Embedding(levels, dim)
        self.rope = Rotary3D(dim // heads)
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        if mode == "adaptive" and not share_refine_weights:
            self.blocks_refine = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
            self.norm_refine = nn.LayerNorm(dim)
        else:
            self.blocks_refine = None
        # Image features and parent contributions have controlled magnitudes.
        self.parent_proj = nn.Linear(dim, dim)
        self.input_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.parent_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.parent_output_norm = nn.LayerNorm(dim, elementwise_affine=False)
        nn.init.eye_(self.parent_proj.weight)
        self.parent_gate = nn.Parameter(torch.full((levels,), math.atanh(parent_gate_init)))
        nn.init.zeros_(self.parent_proj.bias)
        self.decoder = Decoder(dim, in_channels, n_classes, finest)
        # Per-cell class logits from the finest-cell feature grid, for the
        # indicator of intermediate passes (and their deep supervision).
        self.cell_head = (
            nn.Conv3d(dim, n_classes, 1)
            if mode == "adaptive" and indicator in ("cells", "learned") else None
        )
        self.learned_indicator = (
            LearnedIndicator(dim, levels, indicator_width, indicator_detach_features)
            if mode == "adaptive" and indicator == "learned" else None
        )

        scale = torch.tensor(patch_size, dtype=torch.float32)
        for level, grid in enumerate(self.grids):
            self.register_buffer(
                f"centers_{level}", cell_centers(grid).reshape(-1, 3) * scale, persistent=False
            )

        self.last_stats: dict = {}
        self.last_levels: torch.Tensor | None = None  # (B, finest grid) level map of the last pass
        self.reset_training_stats()
        if mode == "uniform":
            # Keep checkpoint keys while excluding permanently unused tensors
            # from optimization and DDP gradient reduction.
            self.tokenizer.freeze_except(self.uniform_level)
            self.parent_proj.requires_grad_(False)
            self.parent_gate.requires_grad_(False)

    supports_compile = True

    def enable_cuda_graphs(self, max_graphs: int = 4) -> None:
        """Opt into exact-shape CUDA replay for initial inference encoder passes.

        Call after loading weights and selecting device/dtype. Capture is lazy
        and has a startup/memory cost. Refinement, CPU and training stay eager.
        """
        from mist.models.octree.inference_graph import InitialEncoderGraph

        self._encoder_graphs = InitialEncoderGraph(self, max_graphs)

    def disable_cuda_graphs(self) -> None:
        """Release cached inference graphs and restore eager encoder execution."""
        self._encoder_graphs = None

    def _clear_encoder_graphs(self) -> None:
        if self._encoder_graphs is not None:
            self._encoder_graphs.clear()

    def train(self, mode: bool = True):
        if mode:
            self._clear_encoder_graphs()
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self._clear_encoder_graphs()
        # Loss statistics are transient device tensors, not model buffers.
        self._indicator_sums = None
        self._indicator_samples = 0
        return super()._apply(fn, recurse)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self._clear_encoder_graphs()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def compile(self, *args, **kwargs) -> None:
        """Compile the static CNN and decoder, keeping dynamic mesh passes eager.

        MIST calls this in place when training.compile is enabled. Compiling
        these modules fuses dense normalization and pointwise operations without
        tracing nonzero, marking or the variable-length transformer sequences.
        Module.compile keeps checkpoint keys unchanged. Inference callers can
        explicitly use the same method after loading a model onto their device.
        """
        self.tokenizer.compile(*args, **kwargs)
        self.decoder.compile(*args, **kwargs)

    def get_encoder_state_dict(self) -> OrderedDict:
        """Image/token encoders and parent conditioning, excluding class heads."""
        prefixes = (
            "tokenizer.",
            "level_embed.",
            "blocks.",
            "norm.",
            "blocks_refine.",
            "norm_refine.",
            "parent_proj.",
            "parent_gate",
        )
        return OrderedDict((k, v) for k, v in self.state_dict().items() if k.startswith(prefixes))

    def reset_training_stats(self) -> None:
        """Reset counters before an epoch; evaluation does not contribute."""
        self._training_stats = {}
        self._training_samples = 0
        self._indicator_sums = None
        self._indicator_samples = 0

    def get_training_stats(self) -> dict[str, float]:
        """Sample-weighted means for this rank's training epoch."""
        stats = (
            {k: v / self._training_samples for k, v in self._training_stats.items()}
            if self._training_samples
            else {}
        )
        if self._indicator_samples:
            split, merge = (self._indicator_sums / self._indicator_samples).tolist()
            stats.update(indicator_split_loss=split, indicator_merge_loss=merge)
        return stats

    def compute_auxiliary_loss(self, output: dict, target: torch.Tensor):
        """Supervise learned policies from labels after forward; never during inference.

        Patch3DTrainer invokes this optional model hook. Keeping labels out of
        forward makes prediction and sliding-window inference label-independent.
        """
        records = output.get("auxiliary_supervision")
        if not records:
            return None
        if target.shape != (output["prediction"].shape[0], 1, *self.patch_size):
            raise ValueError("Indicator targets must match the model's batched voxel labels.")
        split, merge = indicator_losses(records, target, self.sizes, self.indicator_focus_classes)
        if self.training:
            batch = target.shape[0]
            values = torch.stack([split, merge]).detach() * batch
            self._indicator_sums = (
                values if self._indicator_sums is None else self._indicator_sums + values
            )
            self._indicator_samples += batch
        weight = self.indicator_merge_loss_weight
        return self.indicator_loss_weight * (split + weight * merge) / (1 + weight)

    def forward_for_memory_estimation(self, x: torch.Tensor) -> torch.Tensor:
        """Static full-grid pass for MIST's activation planner, including all levels.

        This is only a shape estimate. Training and inference always use forward.
        Full refinement provides an upper bound on token counts; the planner's
        usual activation estimate still needs verification on the real GPU.
        """
        image_features = self._image_features(x)
        indicator_features = (
            self.learned_indicator.prepare(image_features)
            if self.learned_indicator is not None else None
        )
        prev = None
        levels = [self.uniform_level] if self.mode == "uniform" else range(self.n_levels)
        for pass_index, level in enumerate(levels):
            fmap = image_features[level]
            assert fmap is not None
            tokens = self._add_level(fmap.flatten(2).transpose(1, 2), level)
            if prev is not None:
                tokens = tokens + self._parent_features(prev.flatten(2).transpose(1, 2), level)
            pos = getattr(self, f"centers_{level}")[None].expand(x.shape[0], -1, -1)
            h = self._encode(tokens, pos, None, refine=pass_index > 0)
            fmap = h.transpose(1, 2).reshape(x.shape[0], -1, *self.grids[level])
            if self.mode == "adaptive" and level < self.n_levels - 1:
                if self.learned_indicator is not None:
                    self.learned_indicator(
                        indicator_features, upsample(fmap, self._block(level)), pass_index
                    )
                if self.cell_head is not None:
                    self.cell_head(upsample(fmap, self._block(level)))
                else:
                    self.decoder(upsample(fmap, self._block(level)), x)
                prev = upsample(fmap, 2)
        return self.decoder(upsample(fmap, self._block(level)), x)

    # Timing ------------------------------------------------------------------

    def _tick(self, stage: str, device: torch.device) -> None:
        if not self.profile:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        now = time.perf_counter()
        self._ms[stage] = self._ms.get(stage, 0.0) + 1000 * (now - self._t)
        self._t = now

    # Tokens <-> finest grid -------------------------------------------------

    def _block(self, level: int) -> int:
        return 2 ** (self.n_levels - 1 - level)

    def _image_features(self, x: torch.Tensor) -> list[torch.Tensor | None]:
        levels = [self.uniform_level] if self.mode == "uniform" else None
        return self.tokenizer(x, levels)

    def _add_level(self, features: torch.Tensor, level: int) -> torch.Tensor:
        return self.input_norm(features + self.level_embed.weight[level])

    def _parent_features(self, parent: torch.Tensor, level: int) -> torch.Tensor:
        inherited = self.parent_output_norm(self.parent_proj(self.parent_norm(parent)))
        return self.parent_gate[level].tanh() * inherited

    def _tokens(
        self,
        x: torch.Tensor,
        mesh: OctreeMesh,
        prev: torch.Tensor | None,
        image_features: Sequence[torch.Tensor | None],
    ):
        """Leaf tokens, voxel positions and a padding mask, ordered by level per sample."""
        b = x.shape[0]
        if mesh._uniform_level is not None:
            level = mesh._uniform_level
            fmap = image_features[level]
            assert fmap is not None and prev is None
            length = math.prod(self.grids[level])
            # Keep normalization's two-dimensional input identical to the
            # indexed path, including under autocast.
            features = fmap.flatten(2).transpose(1, 2).reshape(b * length, -1)
            tokens = self._add_level(features, level).reshape(b, length, -1)
            positions = getattr(self, f"centers_{level}")[None].expand(b, -1, -1).contiguous()
            mesh._token_layout = level
            return tokens, positions, None, level, [length] * b
        per_sample: list[list[torch.Tensor]] = [[] for _ in range(b)]
        per_sample_pos: list[list[torch.Tensor]] = [[] for _ in range(b)]
        layout = []  # per level: (leaf indices (N, 2), host counts per sample) or None
        leaves = [mesh.leaves(level).flatten(1) for level in range(self.n_levels)]
        counts_tensor = torch.stack([leaf.sum(1) for leaf in leaves])
        # One variable-length extraction and one count transfer for all levels,
        # rather than separate nonzero/count synchronization at each level.
        flat_indices = torch.cat([leaf.flatten() for leaf in leaves]).nonzero()[:, 0]
        counts_by_level = counts_tensor.tolist()
        parts = flat_indices.split([sum(counts) for counts in counts_by_level])
        offset = 0
        for level in range(self.n_levels):
            cells = leaves[level].shape[1]
            local = parts[level] - offset
            offset += b * cells
            if not len(local):
                layout.append(None)
                continue
            indices = torch.stack((local // cells, local % cells), dim=1)
            counts = counts_by_level[level]
            layout.append((indices, counts))
            fmap = image_features[level]
            assert fmap is not None
            feat = fmap.flatten(2).transpose(1, 2)[indices[:, 0], indices[:, 1]]
            feat = self._add_level(feat, level)
            if prev is not None:
                parent = _pool(prev, self._block(level), "avg").flatten(2).transpose(1, 2)
                parent = parent[indices[:, 0], indices[:, 1]]
                feat = feat + self._parent_features(parent, level)
            centers = getattr(self, f"centers_{level}")
            positions = centers[indices[:, 1]].split(counts)
            for i, part in enumerate(feat.split(counts)):
                per_sample[i].append(part)
                per_sample_pos[i].append(positions[i])
        seqs = [torch.cat(s) for s in per_sample]
        lengths = [len(s) for s in seqs]
        tokens = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        pos = nn.utils.rnn.pad_sequence([torch.cat(p) for p in per_sample_pos], batch_first=True)
        mask = None
        if len(set(lengths)) > 1:
            t = torch.arange(tokens.shape[1], device=x.device)
            mask = t[None] < torch.tensor(lengths, device=x.device)[:, None]
        packed_layout = _TokenLayout(layout, counts_tensor)
        mesh._token_layout = packed_layout
        return tokens, pos, mask, packed_layout, lengths

    def _to_grid(self, h: torch.Tensor, mesh: OctreeMesh, layout, lengths) -> torch.Tensor:
        """Leaf features (B, T, D) -> finest grid map (B, D, X, Y, Z), each leaf copied over its cells."""
        b, _, d = h.shape
        if isinstance(layout, int):
            dense = h.transpose(1, 2).reshape(b, d, *self.grids[layout])
            return upsample(dense, self._block(layout)).contiguous()
        if not self.training:
            # Map every finest cell to the token owning it, then gather once.
            # Integer lookups replace repeated channel-wide zero/scatter/expand
            # operations. The final contiguous format matches the original
            # decoder/parent-pooling input exactly.
            owner = mesh.levels.new_zeros(mesh.levels.shape)
            offsets = layout.counts.cumsum(0) - layout.counts
            for level, entry in enumerate(layout.entries):
                if entry is None:
                    continue
                indices, counts = entry
                counts_gpu = layout.counts[level]
                adjustment = offsets[level] - (counts_gpu.cumsum(0) - counts_gpu)
                source = torch.arange(sum(counts), device=h.device) + adjustment[indices[:, 0]]
                lookup = mesh.levels.new_zeros(b, math.prod(self.grids[level]))
                lookup[indices[:, 0], indices[:, 1]] = source
                expanded = upsample(lookup.reshape(b, *self.grids[level]), self._block(level))
                owner = torch.where(mesh.levels == level, expanded, owner)
            gathered = h.gather(1, owner.flatten(1)[..., None].expand(-1, -1, d))
            return gathered.transpose(1, 2).reshape(b, d, *self.grids[-1]).contiguous()
        out = h.new_zeros(b, d, *self.grids[-1])
        offsets = [0] * b
        for level, entry in enumerate(layout.entries):
            if entry is None:
                continue
            indices, counts = entry
            source = torch.cat(
                [h[i, offsets[i] : offsets[i] + c] for i, c in enumerate(counts)]
            )
            offsets = [o + c for o, c in zip(offsets, counts, strict=True)]
            dense = h.new_zeros(b, math.prod(self.grids[level]), d)
            dense[indices[:, 0], indices[:, 1]] = source
            dense = dense.transpose(1, 2).reshape(b, d, *self.grids[level])
            # Non-leaf cells are already zero. Each leaf occupies its entire
            # block, so expansion cannot overlap another level's contribution.
            out = out + upsample(dense, self._block(level))
        return out

    def _encode(self, tokens, pos, mask, refine: bool) -> torch.Tensor:
        if self._encoder_graphs is not None:
            return self._encoder_graphs(tokens, pos, mask, refine)
        return self._encode_eager(tokens, pos, mask, refine)

    def _encode_eager(self, tokens, pos, mask, refine: bool) -> torch.Tensor:
        rope = self.rope(pos)
        dtype = tokens.dtype
        if tokens.device.type in ("cpu", "cuda") and torch.is_autocast_enabled(tokens.device.type):
            dtype = torch.get_autocast_dtype(tokens.device.type)
        # Q/K projections use the autocast dtype. Cast these identical rotary
        # values once per pass instead of once for Q and K in every block.
        rope = tuple(component.to(dtype) for component in rope)
        attn_mask = None if mask is None else mask[:, None, None, :]
        if refine and self.blocks_refine is not None:
            blocks, norm = self.blocks_refine, self.norm_refine
        else:
            blocks, norm = self.blocks, self.norm
        for block in blocks:
            tokens = block(tokens, rope, attn_mask)
        return norm(tokens)

    # Estimate and mark --------------------------------------------------------

    @torch.no_grad()
    def estimate(self, logits: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Per-level score (mean entropy) and safety band, each (B, grid of l).

        logits: voxel logits (B, C, *patch_size) or finest-cell logits
        (B, C, *finest grid); voxel maps are pooled to finest cells first.
        """
        p = logits.float().softmax(dim=1)
        entropy = -(p * p.clamp_min(1e-8).log()).sum(dim=1, keepdim=True)
        fg = 1.0 - p[:, :1]
        if tuple(logits.shape[2:]) != self.grids[-1]:
            finest = self.sizes[-1]
            entropy, fg = F.avg_pool3d(entropy, finest), F.max_pool3d(fg, finest)
        scores, bands = [], []
        for level in range(self.n_levels):
            k = self._block(level)
            scores.append(_pool(entropy, k, "avg")[:, 0])
            if self.band_eps is None:
                bands.append(torch.zeros_like(scores[-1], dtype=torch.bool))
            else:
                hot = (_pool(fg, k, "max") > self.band_eps).float()
                bands.append(F.max_pool3d(hot, 3, 1, 1)[:, 0] > 0)
        return scores, bands

    @torch.no_grad()
    def mark(self, mesh: OctreeMesh, scores, bands) -> list[torch.Tensor]:
        """Choose leaves to split, per sample, among leaves above the finest level."""
        refinable = list(range(self.n_levels - 1))
        cand = [mesh.leaves(level).flatten(1) for level in refinable]
        marks = [torch.zeros_like(c) for c in cand]
        frac = self.refine_frac
        if self.training and self.marking == "topk" and self.train_frac_range is not None:
            frac = random.uniform(*self.train_frac_range)
        cached_indices = None
        layout = mesh._token_layout
        if layout is not None:
            cached_indices = []
            for level in refinable:
                empty = cand[level].new_empty(0, dtype=torch.long)
                if isinstance(layout, int):
                    indices = (
                        torch.arange(cand[level].shape[1], device=mesh.levels.device)
                        if level == layout else empty
                    )
                    cached_indices.append([indices] * mesh.levels.shape[0])
                elif layout.entries[level] is None:
                    cached_indices.append([empty] * mesh.levels.shape[0])
                else:
                    indices, counts = layout.entries[level]
                    cached_indices.append(indices[:, 1].contiguous().split(counts))
        for i in range(mesh.levels.shape[0]):
            # The mesh is unchanged since token extraction. Reuse the exact
            # same ordered leaf coordinates, preserving top-k/Dörfler ties.
            idx = (
                [indices[i] for indices in cached_indices]
                if cached_indices is not None
                else [c[i].nonzero()[:, 0] for c in cand]
            )
            s = torch.cat([scores[level].flatten(1)[i, idx[level]] for level in refinable])
            band = torch.cat([bands[level].flatten(1)[i, idx[level]] for level in refinable])
            n = len(s)
            if n == 0:
                continue
            if self.marking == "topk":
                k = min(n, max(0, round(frac * n)))
                chosen = torch.zeros(n, dtype=torch.bool, device=s.device)
                if k:
                    chosen[(s + band.float() * 1e3).topk(k).indices] = True
            elif self.marking == "dorfler":
                ordered, order = s.sort(descending=True)
                cumulative = ordered.cumsum(0)
                k = int((cumulative < self.theta * cumulative[-1]).sum()) + 1
                chosen = band.clone()
                chosen[order[:k]] = True
            else:
                raise ValueError(f"Unknown marking '{self.marking}'. Choose from {MARKING}.")
            for level, part in zip(refinable, chosen.split([len(j) for j in idx]), strict=True):
                marks[level][i, idx[level]] = part
        return [
            m.reshape(mesh.levels.shape[0], *self.grids[level])
            for level, m in zip(refinable, marks, strict=True)
        ]

    # Forward ------------------------------------------------------------------

    def _learned_merge_candidates(self, mesh, active):
        """Parents whose eight children are current leaves of one level."""
        return [None] + [
            (_pool(mesh.leaves(level)[:, None].float(), 2, "min")[:, 0] > 0)
            & active[:, None, None, None]
            for level in range(1, self.n_levels)
        ]

    def _learned_merge_flags(self, candidates, split_logits, merge_logits, bands):
        """Confident sibling merges, guarded by parent split risk and safety bands."""
        flags = [None]
        for level in range(1, self.n_levels):
            protected = _pool(bands[level][:, None].float(), 2, "max")[:, 0] > 0
            safe = candidates[level] & ~protected
            safe &= merge_logits[level].sigmoid() >= self.learned_merge_threshold
            safe &= split_logits[level - 1].sigmoid() < 0.5
            flags.append(upsample(safe, 2))
        return flags

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict:
        """Logits in eval; in training a dict with "prediction" and the earlier passes' logits."""
        if x.ndim != 5 or tuple(x.shape[2:]) != self.patch_size:
            raise ValueError(f"Expected (B, C, {self.patch_size}), got {tuple(x.shape)}.")
        b = x.shape[0]
        self._ms, self._t = {}, time.perf_counter()
        learned = self.mode == "adaptive" and self.indicator == "learned"
        if learned and self.learned_indicator is None:
            raise RuntimeError("Learned refinement requires a model constructed with indicator='learned'.")
        image_features = self._image_features(x)
        indicator_features = self.learned_indicator.prepare(image_features) if learned else None
        self._tick("tokenizer", x.device)
        start = self.uniform_level if self.mode == "uniform" else 0
        mesh = OctreeMesh(
            torch.full((b, *self.grids[-1]), start, dtype=torch.long, device=x.device),
            self.n_levels,
        )
        mesh._uniform_level = start
        max_passes = 1 if self.mode == "uniform" else self.n_levels
        cells = self.mode == "adaptive" and self.indicator in ("cells", "learned")

        aux, prev, logits = [], None, None
        indicator_records = []
        active = torch.ones(b, dtype=torch.bool, device=x.device)
        stats = {"tokens": 0.0, "passes": 0}
        split_count = mesh.levels.new_zeros(())
        merged_leaf_count = mesh.levels.new_zeros(())
        balance_count = mesh.levels.new_zeros(())
        tokens_per_pass = []
        padded_tokens = 0
        attention_pairs = 0
        for p in range(max_passes):
            tokens, pos, mask, layout, lengths = self._tokens(x, mesh, prev, image_features)
            self._tick("embed", x.device)
            h = self._encode(tokens, pos, mask, refine=p > 0)
            self._tick("transformer", x.device)
            updated = self._to_grid(h, mesh, layout, lengths)
            # A sample whose mesh has converged keeps its final features while
            # other samples continue. Its prediction must not depend on the
            # number of passes needed by another sample in the batch.
            prev = (
                updated
                if prev is None
                else torch.where(active[:, None, None, None, None], updated, prev)
            )
            stats["tokens"] += sum(lengths) / b
            tokens_per_pass.append(sum(lengths) / b)
            padded_tokens += tokens.shape[1]
            attention_pairs += tokens.shape[1] ** 2
            stats["passes"] += 1
            last_levels = mesh.levels.detach()
            if p == max_passes - 1:
                break

            # Estimate from a cheap per-cell prediction, or from a full decode.
            if cells:
                step_logits = self.cell_head(prev)
            else:
                step_logits = self.decoder(prev, x)
            aux.append(step_logits)
            if learned:
                split_logits, merge_logits = self.learned_indicator(indicator_features, prev, p)
                scores = [score.sigmoid() for score in split_logits]
                bands = (
                    self.estimate(step_logits)[1] if self.band_eps is not None
                    else [torch.zeros_like(score, dtype=torch.bool) for score in scores]
                )
                if self.training:
                    split_masks = [
                        mesh.leaves(level) & active[:, None, None, None]
                        for level in range(self.n_levels - 1)
                    ]
            else:
                scores, bands = self.estimate(step_logits)
            self._tick("estimate", x.device)

            marks = self.mark(mesh, scores, bands)
            marks = [mark & active[:, None, None, None] for mark in marks]
            mesh.refine(marks)
            split_count += sum(m.sum() for m in marks)
            if learned:
                candidates = self._learned_merge_candidates(mesh, active)
                if self.training:
                    indicator_records.append({
                        "split_logits": split_logits[:-1], "split_masks": split_masks,
                        "merge_logits": merge_logits[1:], "merge_masks": candidates[1:],
                        "state_logits": step_logits.detach(),
                    })
                if self.learned_merge_threshold is not None:
                    flags = self._learned_merge_flags(
                        candidates, split_logits, merge_logits, bands
                    )
                    mid = mesh.count()
                    mesh.coarsen(flags)
                    merged_leaf_count += (mid - mesh.count()).sum()
            elif self.merge_tol is not None:
                flags = [None] + [
                    (scores[level] < self.merge_tol) & ~bands[level] & active[:, None, None, None]
                    for level in range(1, self.n_levels)
                ]
                mid = mesh.count()
                mesh.coarsen(flags)
                merged_leaf_count += (mid - mesh.count()).sum()
            balance_count += mesh.balance_tensor()
            active = active & (last_levels != mesh.levels).flatten(1).any(1)
            unchanged = not bool(active.any())
            self._tick("mesh", x.device)
            if unchanged:
                # The mesh is final: decode this pass's features (reused if
                # the indicator already decoded them).
                if not cells:
                    logits = aux.pop()
                break

        if logits is None:
            logits = self.decoder(prev, x)
        self._tick("decoder", x.device)

        self.last_levels = last_levels
        counts = torch.stack(
            [split_count, merged_leaf_count, balance_count]
            + [self.last_levels.eq(level).sum() for level in range(self.n_levels)]
        ).tolist()
        stats.update(split=counts[0] / b, merged=counts[1] / 7 / b, balance_splits=counts[2] / b)
        leaves = [counts[level + 3] / self._block(level) ** 3 / b for level in range(self.n_levels)]
        self.last_stats = {
            **stats,
            "leaves": sum(leaves),
            "leaves_per_level": leaves,
            "tokens_per_pass": tokens_per_pass,
            "padded_tokens": padded_tokens,
            "attention_pairs": attention_pairs,
        }
        if self.profile:
            self.last_stats["ms"] = dict(self._ms)
        if self.training:
            # Conditional embeddings/refiner/heads can be absent on an unchanged
            # mesh. A zero dependency gives DDP zero gradients for those tensors
            # while keeping refinement decisions detached from the loss.
            zero = sum(
                parameter.reshape(-1)[0] * 0
                for parameter in self.parameters()
                if parameter.requires_grad
            )
            logits = logits + zero
            for key, value in {
                **stats,
                "leaves": sum(leaves),
                "padded_tokens": padded_tokens,
                "attention_pairs": attention_pairs,
                **{f"leaves_level_{level}": n for level, n in enumerate(leaves)},
                **{f"tokens_pass_{p}": n for p, n in enumerate(tokens_per_pass)},
            }.items():
                self._training_stats[key] = self._training_stats.get(key, 0.0) + b * value
            self._training_samples += b
            # MIST's DeepSupervisionLoss handles interpolation of cell logits.
            output = {"prediction": logits, "deep_supervision": aux}
            if learned:
                output["auxiliary_supervision"] = indicator_records
            return output
        return logits
