"""Preserve every visual token through the LM; pool each query's output separately."""
import torch
import torch.nn.functional as F


def pack_visual_tokens(videos, spatial_lengths=None, index_map=None, pad_to_tokens=None):
    if not videos:
        raise ValueError('Empty visual input')
    lengths = spatial_lengths if spatial_lengths is not None else [v.shape[1] for v in videos]
    slots = list(range(len(videos))) if index_map is None else [int(i) for i in index_map]
    if len(lengths) != len(videos) or not slots:
        raise ValueError('Invalid visual metadata')
    layouts, flat = [], []
    for slot in slots:
        video = videos[slot]
        t, s, d = video.shape
        real_s = int(lengths[slot])
        if not 0 < real_s <= s or t < 1:
            raise ValueError('Invalid spatial/temporal length')
        layouts.append((t, real_s))
        flat.append(video[:, :real_s].reshape(t * real_s, d))
    width = max(x.shape[0] for x in flat)
    if pad_to_tokens is not None:
        if int(pad_to_tokens) < width:
            raise ValueError('Visual token padding cannot truncate the video')
        width = int(pad_to_tokens)
    tokens = torch.stack([F.pad(x, (0, 0, 0, width-x.shape[0])) for x in flat])
    mask = torch.arange(width, device=tokens.device)[None] < torch.tensor(
        [t*s for t,s in layouts], device=tokens.device)[:, None]
    return tokens, mask, layouts


def pool_visual_outputs(pooler, hidden, layouts, pad_to_steps=None):
    rows = hidden.unbind(0) if torch.is_tensor(hidden) else hidden
    if len(rows) != len(layouts):
        raise ValueError('One layout is required per sample')
    # Hidden states are query-conditioned. Two queries referring to the same
    # original video MUST NOT share a pooled output or an autograd branch.
    videos = [row[:t*s].reshape(t, s, -1) for row,(t,s) in zip(rows, layouts)]
    pooled, mask = pooler.pool_ragged_batch(videos, pad_to_steps=pad_to_steps)
    return pooled.mean(dim=2), mask
