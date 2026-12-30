"""Architecture invariants: complete token input, independent query outputs, gradient flow."""

import pytest
import torch

from vlm_grounding.data.gam.online_video import slice_online_batch
from vlm_grounding.models.gam.vtg.post_backbone_pooling import pack_visual_tokens, pool_visual_outputs
from vlm_grounding.models.gam.vtg.spatial_pooler import SpatialAttentionPooler


def test_all_tokens_in_time_major_order_and_no_truncation():
    videos = [torch.arange(2 * 5 * 16.0).reshape(2, 5, 16), torch.randn(3, 7, 16)]
    packed, mask, layouts = pack_visual_tokens(videos, index_map=[0, 1, 0], pad_to_tokens=27)
    assert packed.shape == (3, 27, 16) and layouts == [(2, 5), (3, 7), (2, 5)]
    for i, slot in enumerate([0, 1, 0]):
        expected = videos[slot].flatten(0, 1)
        assert torch.equal(packed[i, mask[i]], expected)
    with pytest.raises(ValueError, match="truncate"):
        pack_visual_tokens(videos, pad_to_tokens=20)


def test_post_pooling_keeps_query_branches_and_temporal_grid():
    torch.manual_seed(19)
    pool = SpatialAttentionPooler(
        dim=16, num_queries=3, num_heads=4, ffn_dim=32, compute_dtype="float32", use_checkpoint=True, time_chunk=2
    )
    x = torch.randn(2, 24, 16, requires_grad=True)
    y, mask = pool_visual_outputs(pool, x, [(2, 5), (2, 5)], pad_to_steps=4)
    assert y.shape == (2, 4, 16) and mask.tolist() == [[True, True, False, False]] * 2
    assert not torch.equal(y[0], y[1])
    y[0].square().sum().backward()
    assert x.grad[0, :10].abs().sum() > 0
    assert torch.count_nonzero(x.grad[0, 10:]) == 0
    assert torch.count_nonzero(x.grad[1]) == 0
    assert pool.attn.in_proj_weight.grad.abs().sum() > 0


def test_masked_padding_cannot_enter_pooling():
    pool = SpatialAttentionPooler(
        dim=16, num_queries=3, num_heads=4, ffn_dim=32, compute_dtype="float32", use_checkpoint=False
    )
    x = torch.randn(2, 24, 16)
    a, _ = pool_visual_outputs(pool, x, [(2, 5), (3, 7)])
    x[0, 10:] = 1e6
    x[1, 21:] = -1e6
    b, _ = pool_visual_outputs(pool, x, [(2, 5), (3, 7)])
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_physical_split_preserves_logical_rope_offset():
    batch = dict(
        input_ids=torch.ones(2, 5, dtype=torch.long),
        targets=[torch.ones(1, 2)] * 2,
        spatial_video_tokens=[torch.randn(2, 5, 16), torch.randn(3, 7, 16)],
        spatial_video_grids=torch.tensor([[2, 1, 5], [3, 1, 7]]),
        spatial_video_index=torch.tensor([0, 1]),
        spatial_video_steps=torch.tensor([2, 3]),
        spatial_video_lengths=torch.tensor([5, 7]),
        spatial_pad_steps=7,
        spatial_pad_tokens=75,
    )
    chunk = slice_online_batch(batch, 0, 1)
    assert chunk["spatial_pad_steps"] == 7 and chunk["spatial_pad_tokens"] == 75
    packed, mask, _ = pack_visual_tokens(
        chunk["spatial_video_tokens"],
        chunk["spatial_video_lengths"],
        chunk["spatial_video_index"],
        chunk["spatial_pad_tokens"],
    )
    assert packed.shape[1] == 75 and mask.sum() == 10


def test_cpu_bfloat_backbone_and_float_pooler():
    pool = SpatialAttentionPooler(
        dim=16, num_queries=3, num_heads=4, ffn_dim=32, compute_dtype="bfloat16", use_checkpoint=True
    )
    features = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    pooled, _ = pool_visual_outputs(pool, features.reshape(1, 10, 16), [(2, 5)], pad_to_steps=2)
    pooled.square().sum().backward()
    assert torch.isfinite(pooled).all()
    assert torch.isfinite(features.grad).all() and features.grad.abs().sum() > 0
