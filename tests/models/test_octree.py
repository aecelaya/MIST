"""Adaptive meshes must work with MIST losses, batches, checkpoints and DDP."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from mist.loss_functions.deep_supervision_wrapper import DeepSupervisionLoss
from mist.loss_functions.loss_registry import get_loss
from mist.models.model_loader import load_pretrained_encoder
from mist.models.model_registry import get_model_from_registry
from mist.models.octree.mist_octree import OctreeMesh
from mist.training import patch_planning


def build(name="octree-adaptive", **kwargs):
    return get_model_from_registry(
        name,
        in_channels=1,
        out_channels=3,
        patch_size=[32] * 3,
        target_spacing=[1] * 3,
        dim=48,
        heads=4,
        depth=1,
        **{"train_frac_range": None, **kwargs},
    )


@pytest.fixture(autouse=True)
def small_cpu_pool():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("name", ["octree-adaptive", "octree-uniform-fine"])
@pytest.mark.parametrize("refine_frac", [0.0, 0.25, 1.0])
def test_multiclass_training_and_evaluation(name, refine_frac):
    torch.manual_seed(42)
    model = build(name, refine_frac=refine_frac, merge_tol=None)
    x = torch.randn(2, 1, 32, 32, 32)
    label = torch.zeros(2, 1, 32, 32, 32, dtype=torch.long)
    label[:, :, 8:24, 8:24, 8:24] = 1
    label[:, :, 14:18, 14:18, 14:18] = 2
    out = model.train()(x)
    assert out["prediction"].shape == (2, 3, 32, 32, 32)
    assert all(a.shape == (2, 3, 4, 4, 4) for a in out["deep_supervision"])
    loss = DeepSupervisionLoss(get_loss("dice_ce")())(
        y_true=label, y_pred=out["prediction"], y_supervision=out["deep_supervision"]
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    if name == "octree-adaptive":
        assert model.cell_head.weight.grad.abs().sum() > 0
    stats = model.get_training_stats()
    assert stats["tokens"] == sum(model.last_stats["tokens_per_pass"])
    assert stats["leaves"] == sum(model.last_stats["leaves_per_level"])
    assert stats["padded_tokens"] >= stats["tokens"]
    with torch.no_grad():
        prediction = model.eval()(x)
    assert prediction.shape == out["prediction"].shape
    assert model.get_training_stats() == stats
    model.reset_training_stats()
    assert model.get_training_stats() == {}


def test_every_leaf_can_refine_through_three_passes():
    model = build(refine_frac=1.0, merge_tol=None).eval()
    model(torch.randn(1, 1, 32, 32, 32))
    assert model.sizes == [32, 16, 8]
    assert model.last_stats["tokens_per_pass"] == [1, 8, 64]
    assert model.last_stats["leaves"] == 64
    assert model.last_levels.eq(2).all()


def test_entropy_accounts_for_all_three_classes():
    model = build()
    # Equally probable liver/tumor is uncertain despite confident foreground.
    logits = torch.tensor([-30.0, 0.0, 0.0]).view(1, 3, 1, 1, 1).expand(1, 3, *model.grids[-1])
    scores, bands = model.estimate(logits)
    assert all(torch.allclose(s, torch.full_like(s, torch.log(torch.tensor(2.0)))) for s in scores)
    assert all(not band.any() for band in bands)
    certain = torch.tensor([0.0, 30.0, 0.0]).view(1, 3, 1, 1, 1).expand_as(logits)
    assert all(s.max() < 1e-5 for s in model.estimate(certain)[0])


def test_mesh_split_merge_and_balance():
    mesh = OctreeMesh(torch.zeros(1, 8, 8, 8, dtype=torch.long), 3)
    marks = [torch.zeros_like(mesh.leaves(level)) for level in range(2)]
    marks[0][0, 0, 0, 0] = True
    mesh.refine(marks)
    assert mesh.count().item() == 15
    flags = [None, mesh.leaves(1), mesh.leaves(2)]
    mesh.coarsen(flags)
    assert mesh.count().item() == 8 and mesh.levels.eq(0).all()
    mesh.refine(marks)
    marks = [torch.zeros_like(mesh.leaves(level)) for level in range(2)]
    marks[1][0, 1, 1, 1] = True
    mesh.refine(marks)
    assert not mesh.is_balanced()
    assert mesh.balance() > 0 and mesh.is_balanced()


def test_encoder_transfer_excludes_segmentation_heads(tmp_path):
    source, target = build(), build()
    path = tmp_path / "model.pt"
    torch.save(source.state_dict(), path)
    head = target.decoder.head[-1].weight.detach().clone()
    _, summary = load_pretrained_encoder(target, str(path))
    assert not summary["skipped"]
    assert set(summary["loaded"]) == set(target.get_encoder_state_dict())
    assert all(not k.startswith(("decoder.", "cell_head.")) for k in summary["loaded"])
    assert torch.equal(head, target.decoder.head[-1].weight)
    for key, value in target.get_encoder_state_dict().items():
        assert torch.equal(value, source.state_dict()[key])


def test_padding_does_not_change_a_samples_prediction():
    model = build(merge_tol=None).eval()
    x = torch.randn(2, 1, 32, 32, 32)
    # Sample zero stays coarse, sample one refines fully: differing sequence lengths.
    original = model.mark

    def mark(mesh, scores, bands):
        marks = original(mesh, scores, bands)
        for level in range(len(marks)):
            marks[level] = mesh.leaves(level).clone()
            marks[level][0] = False
        return marks

    model.mark = mark
    with torch.no_grad():
        batched = model(x)
        first = model(x[:1])
    assert torch.allclose(batched[:1], first, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("name", ["octree-adaptive", "octree-uniform-fine"])
def test_memory_planner_uses_static_full_grids(name):
    assert patch_planning.axis_divisors(name, [128] * 3, [1] * 3) == [32] * 3
    args = (name, 1, 3, [32] * 3, [1] * 3)
    meta = patch_planning._count_activations(*args, "meta")
    real = patch_planning._count_activations(*args, "cpu")
    assert meta == real and meta.activations > 0


@pytest.mark.parametrize("name", ["octree-adaptive", "octree-uniform-fine"])
def test_default_full_size_mesh_has_eight_voxel_finest_cells(name):
    with torch.device("meta"):
        model = get_model_from_registry(name, in_channels=1, out_channels=3, patch_size=[128] * 3)
    assert model.sizes == [32, 16, 8]
    assert model.grids == [(4, 4, 4), (8, 8, 8), (16, 16, 16)]
    if name == "octree-uniform-fine":
        assert model.uniform_level == 2


@pytest.mark.parametrize("name", ["octree-adaptive", "octree-uniform-fine"])
def test_automatic_planning_produces_a_valid_default_mesh(name):
    plan = patch_planning.plan_patch_and_batch(
        architecture=name,
        in_channels=1,
        out_channels=3,
        median_size=[160, 112, 80],
        target_spacing=[1] * 3,
        gpu_memory_bytes=16 * 1024**3,
        amp=True,
        num_cases=100,
        batch_size=2,
    )
    assert all(p <= m for p, m in zip(plan.patch_size, [160, 112, 80], strict=True))
    assert all(p % 32 == 0 for p in plan.patch_size)
    with torch.device("meta"):
        model = get_model_from_registry(
            name, in_channels=1, out_channels=3, patch_size=plan.patch_size
        )
    assert model.sizes == [32, 16, 8]


def test_explicit_legacy_cell_sizes_remain_loadable():
    model = build(coarse=16, refine_frac=1.0, merge_tol=None).eval()
    model.load_state_dict(build(coarse=16).state_dict())
    with torch.no_grad():
        output = model(torch.randn(1, 1, 32, 32, 32))
    assert model.sizes == [16, 8, 4]
    assert model.last_stats["tokens_per_pass"] == [8, 64, 512]
    assert output.shape == (1, 3, 32, 32, 32)


def _ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    # Rank zero never refines, rank one always refines. All parameter gradients
    # still reduce without find_unused_parameters on every step.
    model = DDP(build(refine_frac=float(rank), merge_tol=None).train())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(3):
        optimizer.zero_grad()
        out = model(torch.randn(1, 1, 32, 32, 32))
        loss = out["prediction"].square().mean() + sum(
            a.square().mean() for a in out["deep_supervision"]
        )
        loss.backward()
        optimizer.step()
    dist.destroy_process_group()


def test_real_ddp_with_different_meshes_on_each_rank(tmp_path):
    mp.spawn(_ddp_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2)
