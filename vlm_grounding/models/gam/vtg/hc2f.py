"""Qwen-HC2F: new modules of the Hierarchical Coarse-to-Fine Set Grounder.

Three components (all run inside the caller's autocast(enabled=False) fp32 block):
  - TemporalSetDecoder: 3 layers (slot self-attn -> slot->video cross-attn -> FFN),
        layer-by-layer anchor-relative direct interval refinement; every layer outputs an aux interval.
  - LocalStartEndRefiner: part of the Interval Head. Samples 33 local positions around each coarse start/end;
        slot-conditioned softmax boundary distribution + sub-bin offset -> refined start/end.
  - IntervalConditionedPresenceHead: final slot state + differentiable ROI evidence inside the interval
        + geometry + boundary peak/entropy -> existence logit. The old interval_head compatibility path is disabled.

All time coordinates are normalized to [0,1]. Intervals are forced to 0<=start<end<=1.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _sigmoid_intervals(center: torch.Tensor, log_width: torch.Tensor) -> torch.Tensor:
    """(center, log_width) -> [start,end] in [0,1], start<end enforced."""
    c = center.sigmoid()
    w = log_width.exp().clamp(min=1e-4, max=1.0)
    start = (c - 0.5 * w).clamp(0.0, 1.0 - 1e-3)
    end = (c + 0.5 * w).clamp(0.0, 1.0)
    end = torch.maximum(end, start + 1e-3).clamp(max=1.0)
    return torch.stack([start, end], dim=-1)


def _masked_key_padding(temporal_video_mask: torch.Tensor | None, T: int, B: int, device) -> torch.Tensor | None:
    """key_padding_mask for nn.MultiheadAttention: True means "ignore". Input mask True = valid."""
    if temporal_video_mask is None:
        return None
    return ~temporal_video_mask.bool()


class TemporalSetDecoderLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn: int, dropout: float):
        super().__init__()
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ca = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, dim))
        self.drop = nn.Dropout(dropout)
        # every layer predicts an anchor-relative delta (center, log-width)
        self.delta = nn.Linear(dim, 2)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, slots, video, key_padding_mask):
        # pre-norm slot self-attention
        x = self.norm_sa(slots)
        sa, _ = self.self_attn(x, x, x, need_weights=False)
        slots = slots + self.drop(sa)
        # pre-norm slot -> video cross-attention
        x = self.norm_ca(slots)
        ca, _ = self.cross_attn(x, video, video, key_padding_mask=key_padding_mask, need_weights=False)
        slots = slots + self.drop(ca)
        # FFN
        slots = slots + self.drop(self.ffn(self.norm_ffn(slots)))
        return slots


class TemporalSetDecoder(nn.Module):
    """3-layer set decoder with anchor-relative iterative direct intervals."""

    def __init__(self, hidden_size: int, num_slots: int, anchor_centers: torch.Tensor,
                 dim: int = 512, num_layers: int = 3, num_heads: int = 8, ffn: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.num_slots = num_slots
        self.slot_in = nn.Linear(hidden_size, dim)
        self.video_in = nn.Linear(hidden_size, dim)
        self.video_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([TemporalSetDecoderLayer(dim, num_heads, ffn, dropout) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(dim)
        # initial anchor per slot (center in [0,1], width about 1/num_slots); registered as a buffer (not trained).
        self.register_buffer("anchor_center_logit", torch.logit(anchor_centers.clamp(1e-3, 1 - 1e-3)), persistent=False)
        init_w = torch.full((num_slots,), 1.0 / max(num_slots, 1))
        self.register_buffer("anchor_logwidth", init_w.clamp(min=1e-3).log(), persistent=False)
        self.dim = dim

    def forward(self, moment_hidden, temporal_video_hidden, temporal_video_mask):
        B, K, _ = moment_hidden.shape
        T = temporal_video_hidden.shape[1]
        # The whole HC2F runs inside the caller's fp32 (autocast disabled) block; the backbone output may be bf16,
        # so align it explicitly to this module's weight dtype (fp32) to avoid a mat1/mat2 dtype mismatch in Linear.
        wdtype = self.slot_in.weight.dtype
        moment_hidden = moment_hidden.to(wdtype)
        temporal_video_hidden = temporal_video_hidden.to(wdtype)
        slots = self.slot_in(moment_hidden)
        video = self.video_norm(self.video_in(temporal_video_hidden))
        kpm = _masked_key_padding(temporal_video_mask, T, B, moment_hidden.device)
        # initial anchor-relative center/log-width (one per slot, broadcast over the batch)
        center = self.anchor_center_logit.to(moment_hidden.dtype)[None, :].expand(B, K).clone()
        logw = self.anchor_logwidth.to(moment_hidden.dtype)[None, :].expand(B, K).clone()
        per_layer = []
        for layer in self.layers:
            slots = layer(slots, video, kpm)
            delta = layer.delta(slots)  # [B,K,2]
            center = center + delta[..., 0]
            logw = logw + delta[..., 1]
            per_layer.append(_sigmoid_intervals(center, logw))
        slots = self.out_norm(slots)
        # also return the projected video (refiner/presence reuse the same dim-sized representation)
        return slots, per_layer, video  # slots [B,K,dim]; per_layer: list[B,K,2]; video [B,T,dim]


def _sample_video_at(video, positions, valid_len=None):
    """Sample video[B,T,D] at normalized positions[B,K,P] to obtain [B,K,P,D].

    A fraction f maps to f * (valid_len - 1) within each sample. With no valid_len, use the entire sequence.
    """
    B, T, D = video.shape
    if valid_len is None:
        max_idx = video.new_full((B, 1, 1), float(max(T - 1, 0)))
    else:
        max_idx = (valid_len.to(positions.dtype) - 1.0).clamp(min=0.0).view(B, 1, 1)
    idx = positions.clamp(0.0, 1.0) * max_idx  # [B,K,P] per-sample scale to valid range
    lo = torch.minimum(idx.floor(), max_idx).clamp(min=0.0)
    hi = torch.minimum(lo + 1.0, max_idx)
    frac = (idx - lo).unsqueeze(-1)  # [B,K,P,1]
    lo_e = lo.long().unsqueeze(-1).expand(-1, -1, -1, D)
    hi_e = hi.long().unsqueeze(-1).expand(-1, -1, -1, D)
    vexp = video.unsqueeze(1).expand(B, positions.shape[1], T, D)
    v_lo = torch.gather(vexp, 2, lo_e)
    v_hi = torch.gather(vexp, 2, hi_e)
    return v_lo * (1 - frac) + v_hi * frac  # [B,K,P,D]


class LocalStartEndRefiner(nn.Module):
    """Refine each coarse start and end with a slot-conditioned distribution over 33 nearby positions."""

    def __init__(self, dim: int, num_positions: int = 33):
        super().__init__()
        self.P = num_positions
        self.start_q = nn.Linear(dim, dim)
        self.end_q = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.log_tau = nn.Parameter(torch.tensor(0.0))

    def _refine_one(self, q, video_dim, center_pos, radius_norm, valid_len):
        # center_pos [B,K], radius_norm [B,K] -> P positions (normalized fractions of the true video)
        offs = torch.linspace(-1.0, 1.0, self.P, device=q.device, dtype=q.dtype)  # [P]
        positions = (center_pos.unsqueeze(-1) + offs[None, None, :] * radius_norm.unsqueeze(-1)).clamp(
            0.0, 1.0
        )  # [B,K,P]
        sampled = _sample_video_at(video_dim, positions, valid_len)  # [B,K,P,D]
        k = self.key(sampled)  # [B,K,P,D]
        logits = (q.unsqueeze(2) * k).sum(-1) * self.log_tau.exp()  # [B,K,P]
        prob = logits.softmax(-1)
        expected = (prob * positions).sum(-1)  # [B,K] normalized position
        return expected.clamp(0.0, 1.0), logits, positions

    def forward(self, slots_dim, video_dim, coarse_intervals, T, valid_len=None):
        # coarse_intervals [B,K,2] normalized. video_dim [B,T,dim] (projected). slots_dim [B,K,dim].
        B, K, _ = coarse_intervals.shape
        cs, ce = coarse_intervals[..., 0], coarse_intervals[..., 1]
        width = (ce - cs).clamp(min=1e-4)
        # search radius: clamp(0.5*coarse_width*valid_len, 8, 64) tokens, then normalized by the valid length
        if valid_len is None:
            vlen = coarse_intervals.new_full((B, 1), float(max(T, 1)))
        else:
            vlen = valid_len.to(coarse_intervals.dtype).view(B, 1)
        vl = (vlen - 1.0).clamp(min=1.0)  # [B,1]
        radius_tok = (0.5 * width * vlen).clamp(8.0, 64.0)  # [B,K]
        radius_norm = radius_tok / vl  # [B,K]
        s_ref, s_logits, s_pos = self._refine_one(self.start_q(slots_dim), video_dim, cs, radius_norm, valid_len)
        e_ref, e_logits, e_pos = self._refine_one(self.end_q(slots_dim), video_dim, ce, radius_norm, valid_len)
        s_ref = s_ref.clamp(0.0, 1.0 - 1e-3)
        e_ref = torch.maximum(e_ref, s_ref + 1e-3).clamp(max=1.0)
        refined = torch.stack([s_ref, e_ref], dim=-1)
        return refined, s_logits, e_logits, s_pos, e_pos


def _roi_pool(video_dim, intervals, T, valid_len=None, softness=0.02):
    """Pool video_dim[B,T,D] over normalized intervals[B,K,2] to obtain [B,K,D].

    Each interval is relative to the valid length of its own sample. Padding is excluded from the mean.
    """
    B, Tt, D = video_dim.shape
    ar = torch.arange(Tt, device=video_dim.device, dtype=video_dim.dtype)  # [T]
    if valid_len is None:
        pos = (ar / float(max(Tt - 1, 1)))[None, :].expand(B, Tt)  # [B,T]
        vmask = None
    else:
        vl = (valid_len.to(video_dim.dtype) - 1.0).clamp(min=1.0).view(B, 1)  # [B,1]
        pos = ar[None, :] / vl  # [B,T] per sample: the valid region maps to [0,1], padding positions to >1
        vmask = ar[None, :] < valid_len.to(video_dim.dtype).view(B, 1)  # [B,T]
    s = intervals[..., 0:1]
    e = intervals[..., 1:2]  # [B,K,1]
    posK = pos[:, None, :]  # [B,1,T]
    w = (torch.sigmoid((posK - s) / softness)
         * torch.sigmoid((e - posK) / softness))  # [B,K,T]
    if vmask is not None:
        w = w * vmask[:, None, :].to(w.dtype)  # mask out padding
    w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)
    return torch.einsum("bkt,btd->bkd", w, video_dim)


class IntervalConditionedPresenceHead(nn.Module):
    """existence logit: slot state + ROI evidence + geometry + boundary peak/entropy (+ optional global)."""

    def __init__(self, dim: int, use_global: bool = True, init_prob: float = 0.0944):
        super().__init__()
        self.use_global = use_global
        extra = 4  # center,width,start_peak?,end_peak? -> use center,width,start_entropy,end_entropy
        in_dim = dim + dim + extra + (dim if use_global else 0)
        self.mlp = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.LayerNorm(dim), nn.Linear(dim, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, math.log(init_prob / (1 - init_prob)))

    def forward(self, slots_dim, video_dim, intervals, T, start_logits=None, end_logits=None, valid_len=None):
        B, K, D = slots_dim.shape
        roi = _roi_pool(video_dim, intervals.detach(), T, valid_len)  # detach interval geometry into presence
        center = intervals[..., 0:1].detach() + 0.5 * (intervals[..., 1:2] - intervals[..., 0:1]).detach()
        width = (intervals[..., 1:2] - intervals[..., 0:1]).detach()
        def _entropy(lg):
            if lg is None:
                return torch.zeros(B, K, 1, device=slots_dim.device, dtype=slots_dim.dtype)
            p = lg.softmax(-1).clamp(min=1e-8)
            return (-(p * p.log()).sum(-1, keepdim=True))
        feats = [slots_dim, roi, center, width, _entropy(start_logits), _entropy(end_logits)]
        if self.use_global:
            if valid_len is None:
                g = video_dim.mean(1, keepdim=True).expand(B, K, D)
            else:
                ar = torch.arange(video_dim.shape[1], device=video_dim.device, dtype=video_dim.dtype)
                vm = (ar[None, :] < valid_len.to(video_dim.dtype).view(B, 1)).to(video_dim.dtype)  # [B,T]
                gsum = (video_dim * vm[:, :, None]).sum(1)  # [B,D] valid tokens only
                g = (gsum / valid_len.to(video_dim.dtype).view(B, 1)).unsqueeze(1).expand(B, K, D)
            feats.append(g)
        x = torch.cat(feats, dim=-1)
        return self.mlp(x).squeeze(-1)  # [B,K] logit
