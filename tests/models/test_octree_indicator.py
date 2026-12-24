"""Learned octree policies must preserve labels, gradients, budgets and DDP."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from mist.loss_functions.deep_supervision_wrapper import DeepSupervisionLoss
from mist.loss_functions.loss_registry import get_loss
from mist.models.model_loader import load_model_from_config
from mist.models.model_registry import get_model_from_registry
from mist.models.octree.learned_indicator import (
    LearnedIndicator,
    balanced_binary_loss,
    indicator_targets,
)
from mist.models.octree.mist_octree import OctreeMesh


def build(**kwargs):
    return get_model_from_registry(
        "octree-adaptive",
        in_channels=1,
        out_channels=3,
        patch_size=[32] * 3,
        dim=48,
        heads=4,
        depth=1,
        coarse=16,
        tokenizer_width=4,
        train_frac_range=None,
        indicator="learned",
        indicator_width=8,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def small_pool():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("classes", [2, 3, 5])
def test_default_focus_includes_every_foreground_class(classes):
    model = get_model_from_registry(
        "octree-adaptive", in_channels=1, out_channels=classes,
        patch_size=[32] * 3, indicator="learned",
    )
    assert model.indicator_focus_classes == tuple(range(1, classes))
    target = torch.ones(1, 1, 16, 16, 16, dtype=torch.long)
    logits = F.one_hot(target[:, 0], classes).movedim(-1, 1).float() * 10
    split, merge = indicator_targets(target, logits, [16, 8, 4])
    assert split[0].all() and not merge[0].any()


def test_explicit_focus_list_and_empty_list_override_default():
    assert build(indicator_focus_classes=[2]).indicator_focus_classes == (2,)
    model = build(indicator_focus_classes=[])
    assert model.indicator_focus_classes == ()
    target = torch.ones(1, 1, 16, 16, 16, dtype=torch.long)
    logits = F.one_hot(target[:, 0], 3).movedim(-1, 1).float() * 10
    split, merge = indicator_targets(target, logits, [16, 8, 4], model.indicator_focus_classes)
    assert not split[0].any() and merge[0].all()


def test_targets_preserve_tiny_structures_and_mixed_sibling_groups():
    target = torch.ones(1, 1, 16, 16, 16, dtype=torch.long)
    target[:, :, 8:] = 2
    logits = F.one_hot(target[:, 0], 3).movedim(-1, 1).float() * 10
    split, merge = indicator_targets(target, logits, [16, 8, 4], [])
    assert split[0].all() and not split[1].any()
    assert not merge[0].any() and merge[1].all()
    target.fill_(1)
    target[:, :, 1, 1, 1] = 2
    logits[:, 1] = 10
    logits[:, 2] = 0
    split, merge = indicator_targets(target, logits, [16, 8, 4], (2,))
    assert split[0].all() and split[1].sum() == 1 and not merge[0].any()


def test_focus_targets_and_prediction_errors_prevent_unsafe_merges():
    target = torch.full((1, 1, 16, 16, 16), 2, dtype=torch.long)
    logits = F.one_hot(target[:, 0], 3).movedim(-1, 1).float() * 10
    split, merge = indicator_targets(target, logits, [16, 8, 4], [])
    assert not split[0].any() and merge[0].all()
    split, merge = indicator_targets(target, logits, [16, 8, 4], (2,))
    assert split[0].all() and not merge[0].any()


def test_focus_splits_prioritize_tumor_while_merges_protect_other_boundaries():
    target = torch.zeros(1, 1, 16, 16, 16, dtype=torch.long)
    target[:, :, :8] = 1
    logits = F.one_hot(target[:, 0], 3).movedim(-1, 1).float() * 10
    split, merge = indicator_targets(target, logits, [16, 8, 4], (2,))
    assert not split[0].any() and not merge[0].any()
    assert merge[1].all()
    # A confident false-positive tumor becomes a split target even with no
    # ground-truth tumor in the cell.
    logits[:, :, 0, 0, 0] = 0
    logits[:, 2, 0, 0, 0] = 10
    split, merge = indicator_targets(target, logits, [16, 8, 4], (2,))
    assert split[0].all() and not merge[0].any()
    target.zero_()
    logits.zero_()
    logits[:, 0] = 10
    logits[:, :, 0, 0, 0] = 0
    logits[:, 2, 0, 0, 0] = 10
    split, merge = indicator_targets(target, logits, [16, 8, 4])
    assert split[0].all() and not merge[0].any()


def test_binary_loss_balances_classes_and_handles_empty_masks():
    logits = torch.tensor([-2.0, 1.0, 1.0, 1.0], requires_grad=True)
    target = torch.tensor([True, False, False, False])
    mask = torch.ones(4, dtype=torch.bool)
    loss, present = balanced_binary_loss(logits, target, mask)
    raw = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    assert torch.allclose(loss, (raw[0] + raw[1:].mean()) / 2) and present == 1
    loss, present = balanced_binary_loss(logits, target, ~mask)
    loss.backward()
    assert loss == 0 and present == 0 and logits.grad.eq(0).all()


@pytest.mark.parametrize("detach", [False, True])
def test_policy_losses_train_heads_and_optionally_shared_features(detach):
    torch.manual_seed(5)
    model = build(
        indicator_detach_features=detach,
        refine_frac=1,
        learned_merge_threshold=None,
        indicator_focus_classes=[2],
    ).train()
    image = torch.randn(2, 1, 32, 32, 32)
    label = torch.zeros(2, 1, 32, 32, 32, dtype=torch.long)
    label[:, :, 8:24, 8:24, 8:24] = 1
    label[:, :, 12:20, 12:20, 12:20] = 2
    calls = []
    hook = model.tokenizer.register_forward_hook(lambda *_: calls.append(1))
    output = model(image)
    hook.remove()
    assert len(calls) == 1 and model.last_stats["tokens_per_pass"] == [8, 64, 512]
    loss = model.compute_auxiliary_loss(output, label)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert model.learned_indicator.split.weight.grad.abs().sum() > 0
    assert model.learned_indicator.merge[-1].weight.grad.abs().sum() > 0
    gradient = model.tokenizer.stem.body[0].weight.grad
    assert (gradient is None) if detach else gradient.abs().sum() > 0
    stats = model.get_training_stats()
    assert stats["indicator_split_loss"] > 0 and stats["indicator_merge_loss"] > 0
    with torch.no_grad():
        prediction = model.eval()(image)
    assert prediction.shape == output["prediction"].shape and torch.isfinite(prediction).all()
    assert model.get_training_stats() == stats


def test_heads_condition_on_state_and_pass_and_pool_sibling_information():
    torch.manual_seed(3)
    head = LearnedIndicator(8, 3, 4)
    images = [torch.randn(2, 8, *[g] * 3) for g in [2, 4, 8]]
    images = head.prepare(images)
    state = torch.randn(2, 8, 8, 8, 8)
    first, merge = head(images, state, 0)
    second, _ = head(images, state, 1)
    assert [p.shape[1:] for p in first] == [(2, 2, 2), (4, 4, 4), (8, 8, 8)]
    assert merge[0] is None and merge[1].shape == (2, 2, 2, 2)
    assert merge[2].shape == (2, 4, 4, 4) and not torch.equal(first[0], second[0])
    changed, _ = head(images, torch.zeros_like(state), 0)
    assert not torch.equal(first[0], changed[0])


def test_static_memory_forward_includes_learned_heads():
    with torch.device("meta"):
        model = build()
    calls = []
    handle = model.learned_indicator.register_forward_hook(lambda *_: calls.append(1))
    prediction = model.forward_for_memory_estimation(
        torch.empty(1, 1, 32, 32, 32, device="meta")
    )
    handle.remove()
    assert prediction.shape == (1, 3, 32, 32, 32) and calls


def test_policy_statistics_reset_when_model_dtype_changes():
    model = build().train()
    labels = torch.zeros(1, 1, 32, 32, 32, dtype=torch.long)
    model.compute_auxiliary_loss(model(torch.randn(1, 1, 32, 32, 32)), labels)
    assert model._indicator_sums is not None
    model.double()
    assert model._indicator_sums is None and model._indicator_samples == 0
    loss = model.compute_auxiliary_loss(
        model(torch.randn(1, 1, 32, 32, 32, dtype=torch.float64)), labels
    )
    assert torch.isfinite(loss) and model.get_training_stats()["indicator_split_loss"] > 0


def test_merge_flags_require_complete_siblings_and_low_parent_split_risk():
    model = build().eval()
    mesh = OctreeMesh(torch.zeros(1, *model.grids[-1], dtype=torch.long), 3)
    marks = [torch.zeros_like(mesh.leaves(level)) for level in range(2)]
    marks[0][0, 0, 0, 0] = True
    mesh.refine(marks)
    active = torch.ones(1, dtype=torch.bool)
    candidates = model._learned_merge_candidates(mesh, active)
    assert candidates[1].sum() == 1 and candidates[2].sum() == 0
    split = [torch.full((1, *g), -10.0) for g in model.grids]
    merge = [None] + [torch.full((1, *model.grids[level - 1]), 10.0) for level in range(1, 3)]
    bands = [torch.zeros_like(p, dtype=torch.bool) for p in split]
    flags = model._learned_merge_flags(candidates, split, merge, bands)
    assert flags[1].sum() == 8
    split[0][0, 0, 0, 0] = 10
    assert not model._learned_merge_flags(candidates, split, merge, bands)[1].any()
    split[0].fill_(-10)
    bands[1][0, 0, 0, 0] = True
    assert not model._learned_merge_flags(candidates, split, merge, bands)[1].any()


def test_learned_checkpoint_roundtrip_and_legacy_uniform_behavior(tmp_path):
    model = build().eval()
    path = tmp_path / "learned.pt"
    torch.save(model.state_dict(), path)
    config = {
        "model": {
            "architecture": "octree-adaptive",
            "params": dict(
                in_channels=1,
                out_channels=3,
                dim=48,
                heads=4,
                depth=1,
                coarse=16,
                tokenizer_width=4,
                indicator="learned",
                indicator_width=8,
                train_frac_range=None,
            ),
        },
        "spatial_config": {"patch_size": [32] * 3, "target_spacing": [1] * 3},
    }
    loaded = load_model_from_config(str(path), config).eval()
    assert loaded.learned_indicator is not None
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())
    assert not any(k.startswith("learned_indicator.") for k in model.get_encoder_state_dict())
    uniform = get_model_from_registry(
        "octree-uniform-fine",
        in_channels=1,
        out_channels=3,
        patch_size=[32] * 3,
        dim=48,
        heads=4,
        depth=1,
        tokenizer_width=4,
        indicator="learned",
    )
    assert uniform.learned_indicator is None
    output = uniform(torch.randn(1, 1, 32, 32, 32))
    assert "auxiliary_supervision" not in output
    assert uniform.compute_auxiliary_loss(output, torch.zeros(1, 1, 32, 32, 32)) is None


@pytest.mark.parametrize("classes", [2, 5])
def test_learned_supervision_supports_generic_class_counts(classes):
    model = get_model_from_registry(
        "octree-adaptive", in_channels=1, out_channels=classes, patch_size=[32] * 3,
        dim=48, heads=4, depth=1, coarse=16, tokenizer_width=4,
        train_frac_range=None, indicator="learned", indicator_width=8,
        indicator_focus_classes=[classes - 1], learned_merge_threshold=None,
    ).train()
    output = model(torch.randn(1, 1, 32, 32, 32))
    labels = torch.randint(classes, (1, 1, 32, 32, 32))
    loss = model.compute_auxiliary_loss(output, labels)
    loss.backward()
    assert torch.isfinite(loss) and model.learned_indicator.split.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"indicator_width": 1},
        {"indicator_loss_weight": -1},
        {"indicator_merge_loss_weight": float("nan")},
        {"learned_merge_threshold": 1.1},
        {"indicator_focus_classes": [0]},
        {"indicator_focus_classes": [3]},
        {"indicator_focus_classes": [2, 2]},
    ],
)
def test_invalid_policy_options_fail(kwargs):
    # Use the registry directly to avoid duplicate builder keyword overrides.
    params = dict(
        in_channels=1,
        out_channels=3,
        patch_size=[32] * 3,
        dim=48,
        heads=4,
        depth=1,
        indicator="learned",
        **kwargs,
    )
    with pytest.raises(ValueError):
        get_model_from_registry("octree-adaptive", **params)


def _learned_ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    model = DDP(build(refine_frac=float(rank), learned_merge_threshold=None).train())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = DeepSupervisionLoss(get_loss("dice_ce")())
    for _ in range(3):
        optimizer.zero_grad()
        image = torch.randn(1, 1, 32, 32, 32)
        target = torch.zeros(1, 1, 32, 32, 32, dtype=torch.long)
        target[:, :, 10:22, 10:22, 10:22] = 2
        output = model(image)
        loss = criterion(target, output["prediction"], output["deep_supervision"])
        loss = loss + model.module.compute_auxiliary_loss(output, target)
        loss.backward()
        optimizer.step()
        assert torch.isfinite(loss)
    dist.destroy_process_group()


def test_learned_indicator_real_ddp_different_meshes(tmp_path):
    mp.spawn(_learned_ddp_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
