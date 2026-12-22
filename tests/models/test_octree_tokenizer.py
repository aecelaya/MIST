"""CNN tokenizer shapes, normalized features, and reusable scale projections."""

import pytest
import torch

from mist.models.octree.tokenizer import CNNTokenizer


@pytest.fixture(autouse=True)
def small_cpu_pool():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("sizes", [(32, 16, 8), (16, 8, 4)])
def test_pyramid_handles_multiple_channels_and_single_cell_grids(sizes):
    tokenizer = CNNTokenizer(3, 48, sizes, width=4)
    image = torch.randn(2, 3, 32, 32, 32)
    features = tokenizer(image)
    for size, feature in zip(sizes, features, strict=True):
        assert feature.shape == (2, 48, *([32 // size] * 3))
        assert torch.isfinite(feature).all()
        magnitude = feature.square().mean(1).sqrt()
        assert magnitude.max() <= 1 + 1e-6
        assert magnitude.median() > 0.99


def test_requesting_fine_features_skips_deeper_stages():
    tokenizer = CNNTokenizer(1, 48, [32, 16, 8], width=4)
    calls = []
    handles = [
        stage.register_forward_hook(lambda *_: calls.append(1)) for stage in tokenizer.stages
    ]
    features = tokenizer(torch.randn(1, 1, 32, 32, 32), levels=[2])
    for handle in handles:
        handle.remove()
    assert len(calls) == 3 and features[:2] == [None, None]
    assert features[2].shape == (1, 48, 4, 4, 4)


@pytest.mark.parametrize("width", [0, 1, 1.5])
def test_invalid_stem_width_is_rejected(width):
    with pytest.raises(ValueError, match="tokenizer_width"):
        CNNTokenizer(1, 48, [32, 16, 8], width)
