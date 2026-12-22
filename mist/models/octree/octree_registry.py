"""Native MIST builders for adaptive and uniform octree tokens."""

from mist.models.model_registry import register_model
from mist.models.octree.mist_octree import OctreeTokenViT


def _build(mode: str, **kwargs) -> OctreeTokenViT:
    kwargs = dict(kwargs)
    kwargs.pop("target_spacing", None)
    kwargs["n_classes"] = kwargs.pop("out_channels")
    kwargs["mode"] = mode
    return OctreeTokenViT(**kwargs)


@register_model("octree-adaptive")
def create_octree_adaptive(**kwargs) -> OctreeTokenViT:
    """Shared CNN tokens with uncertainty refinement over 32, 16, and 8 voxel cells."""
    return _build("adaptive", **kwargs)


@register_model("octree-uniform-fine")
def create_octree_uniform_fine(**kwargs) -> OctreeTokenViT:
    """The same CNN tokenizer on a one-pass uniform mesh of 8 voxel cells by default."""
    return _build("uniform", **kwargs)
