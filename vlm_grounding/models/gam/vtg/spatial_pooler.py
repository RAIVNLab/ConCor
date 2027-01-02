"""Trainable, non-text-conditioned spatial attention pooling over frozen vision tokens.

Replaces the legacy global spatial mean that produced the ``[T, 1024]`` feature farm.  The
input is the frozen Qwen3.5 vision tower's post-merger output straight from the BF16 unpooled
cache: ``[T, S, 1024]`` bfloat16, with ``S = spatial_h * spatial_w`` **variable per video**.
The output is ``[T, K, 1024]`` -- ``K`` learned spatial queries per temporal token.

Mathematical structure (fixed by the experiment contract; identical for K=1 and K=4).  Every
valid temporal step is computed independently and *all* temporal steps share the module::

    Xn = LN_input(X)                    # [S, 1024]
    Q  = learned_queries                # [K, 1024]   text-independent, trainable
    A  = MHA(Q, Xn, Xn, spatial_mask)   # [K, 1024]
    U  = Q + A
    Z  = U + FFN(LN_ffn(U))             # [K, 1024]

No text conditioning, auxiliary loss, multi-layer Q-Former, temporal pooling, spatial token
dropping, positional embedding, output LayerNorm, or dropout. Exp10 optionally adds a
parameter-free raw spatial mean shortcut: output = Z + mean_S(X), broadcast over K queries.
The default input_residual="none" retains the original output exactly.

Independence across temporal steps is what lets us fold time into the attention batch
dimension: one ``nn.MultiheadAttention`` call over ``[N, S, 1024]`` computes ``N`` temporal
steps at once and is mathematically identical to ``N`` separate single-step calls.  That is
also why time chunking is exact rather than an approximation.

Numerics.  The parameters are kept in float32 while the heavy projections run in bfloat16
under a local ``autocast`` scope.  A pooler trained from scratch at ``lr = 1e-4`` on top of
weights whose magnitude is ~3e-2 produces relative updates of ~3e-3, which is at/below the
bfloat16 relative resolution (2^-8 = 3.9e-3), so bfloat16 *master* weights would silently
round a large fraction of the updates to a no-op.  This mirrors the reference project's
choice to keep its newly-initialised heads in float32 while the pretrained backbone stays
bfloat16.  ``reports/verification.md`` records the measured no-op-update fraction for both
dtypes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_checkpoint


class SpatialAttentionPooler(nn.Module):
    """One cross-attention block pooling ``S`` spatial tokens into ``K`` queries per frame."""

    def __init__(
        self,
        dim: int = 1024,
        num_queries: int = 1,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        layer_norm_eps: float = 1e-5,
        query_init_std: float = 0.02,
        compute_dtype: str = "bfloat16",
        time_chunk: int = 128,
        use_checkpoint: bool = True,
        input_residual: str = "none",
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        if num_queries < 1:
            raise ValueError(f"num_queries (K) must be >= 1, got {num_queries}")
        self.dim = int(dim)
        self.num_queries = int(num_queries)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.ffn_dim = int(ffn_dim)
        self.layer_norm_eps = float(layer_norm_eps)
        self.query_init_std = float(query_init_std)
        self.time_chunk = int(time_chunk)
        self.use_checkpoint = bool(use_checkpoint)
        if input_residual not in {"none", "raw_mean"}:
            raise ValueError(f"Unknown input residual: {input_residual}")
        self.input_residual = input_residual
        self._compute_dtype_name = str(compute_dtype)

        # Text-independent learned queries.  This is the only parameter that is *not* left at
        # the PyTorch module default initialisation.
        self.queries = nn.Parameter(torch.empty(self.num_queries, self.dim))

        self.ln_input = nn.LayerNorm(self.dim, eps=self.layer_norm_eps)
        self.attn = nn.MultiheadAttention(
            self.dim,
            self.num_heads,
            dropout=0.0,
            bias=True,
            batch_first=True,
        )
        self.ln_ffn = nn.LayerNorm(self.dim, eps=self.layer_norm_eps)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.ffn_dim, bias=True),
            nn.GELU(approximate="none"),
            nn.Linear(self.ffn_dim, self.dim, bias=True),
        )
        self.reset_parameters()

    # ------------------------------------------------------------------ init
    def reset_parameters(self) -> None:
        """Only the learned queries deviate from PyTorch module defaults.

        ``normal_(0, std)`` draws the same distribution as ``randn(K, dim) * std``.  Each row
        is an independent draw, so for K > 1 the queries are never symmetric at init (asserted
        by the verification suite).
        """
        nn.init.normal_(self.queries, mean=0.0, std=self.query_init_std)

    @torch.no_grad()
    def apply_mean_warmstart(self, mode: str = "zero_q_random_k") -> None:
        """Start from a spatial mean while leaving a learnable attention direction.

        The default zeros Wq, preserves random Wk, sets Wv/Wo to identity and
        zeros the last FFN layer. Thus Z = E + mean_S(LN_input(X)) initially,
        exactly matching the legacy output, but Wq/bq can receive gradients.
        K=1 keeps the legacy E=0; K>1 keeps small random E to distinguish queries.
        The existing query redraw and its RNG consumption are preserved.

        random_q_zero_k and zero_q_identity_k also start at the exact mean.
        random_q_random_k retains both constructor projections and is a NEAR-mean
        ablation, not an exact-mean initialization. legacy_zero_qk reproduces the
        historical dead attention state solely for controlled comparisons.

        This is a construction-time initializer. Loading an old checkpoint restores
        its old tensors and optimizer state; it does not repair that checkpoint.
        """
        # Q and K must not BOTH be zero: scores = Q K^T then has zero derivatives
        # with respect to both projections and spatial attention stays uniform forever.
        # The default preserves the constructor's random K and zeros only Q, keeping
        # the exact original mean output while allowing Q (including its bias) to learn.
        # Other modes are explicit ablations; legacy_zero_qk is only for reproduction.
        modes = {"zero_q_random_k", "random_q_zero_k", "zero_q_identity_k",
                 "random_q_random_k", "legacy_zero_qk"}
        if mode not in modes:
            raise ValueError(f"Unknown mean warm-start mode: {mode}")
        dim = self.dim
        # nn.MultiheadAttention.in_proj_weight is [3*dim, dim] = [Wq; Wk; Wv]
        w = self.attn.in_proj_weight
        if mode in {"zero_q_random_k", "zero_q_identity_k", "legacy_zero_qk"}:
            w[:dim].zero_()
        if mode in {"random_q_zero_k", "legacy_zero_qk"}:
            w[dim:2 * dim].zero_()
        elif mode == "zero_q_identity_k":
            w[dim:2 * dim].copy_(torch.eye(dim, dtype=w.dtype, device=w.device))
        w[2 * dim:3 * dim].copy_(torch.eye(dim, dtype=w.dtype, device=w.device))  # Wv = I
        if self.attn.in_proj_bias is not None:
            self.attn.in_proj_bias.zero_()
        self.attn.out_proj.weight.copy_(torch.eye(dim, dtype=w.dtype, device=w.device))  # Wo = I
        if self.attn.out_proj.bias is not None:
            self.attn.out_proj.bias.zero_()
        if self.num_queries == 1:
            self.queries.zero_()                               # Q = 0 -> Z = A = mean_S(Xn)
        else:
            # keep randn*0.02 queries to break the K-token symmetry (see docstring)
            nn.init.normal_(self.queries, mean=0.0, std=self.query_init_std)
        # zero the FFN's LAST layer so FFN(...) = 0 at init (residual passes A through unchanged)
        last = self.ffn[-1]
        last.weight.zero_()
        if last.bias is not None:
            last.bias.zero_()
        self._mean_warmstart = True
        self._mean_warmstart_mode = mode

    @property
    def compute_dtype(self) -> torch.dtype:
        return {"bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32}[self._compute_dtype_name]

    def config_dict(self) -> dict:
        """Everything needed to rebuild this module -- persisted into every checkpoint."""
        return {
            "dim": self.dim,
            "num_queries": self.num_queries,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "ffn_dim": self.ffn_dim,
            "layer_norm_eps": self.layer_norm_eps,
            "query_init_std": self.query_init_std,
            "compute_dtype": self._compute_dtype_name,
            "time_chunk": self.time_chunk,
            "use_checkpoint": self.use_checkpoint,
            "input_residual": self.input_residual,
            "mean_warmstart_mode": getattr(self, "_mean_warmstart_mode", None),
            "num_parameters": sum(p.numel() for p in self.parameters()),
        }

    # --------------------------------------------------------------- forward
    def _block(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """``[N, S, D] -> [N, K, D]`` for N independent temporal steps."""
        normalized = self.ln_input(tokens)
        queries = self.queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        attended, _ = self.attn(
            queries,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        pooled = queries + attended
        output = pooled + self.ffn(self.ln_ffn(pooled))
        if self.input_residual == "raw_mean":
            # S -> 1 is required because the pooler maps S inputs to K learned
            # queries. Accumulate in FP32 and broadcast the SAME raw visual
            # summary to every query; do not reduce the temporal dimension.
            if key_padding_mask is None:
                shortcut = tokens.mean(dim=1, keepdim=True, dtype=torch.float32)
            else:
                valid = ~key_padding_mask
                shortcut = tokens.float().masked_fill(key_padding_mask[..., None], 0).sum(dim=1, keepdim=True)
                shortcut = shortcut / valid.sum(dim=1, keepdim=True)[..., None]
            output = output + shortcut
        return output

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        time_chunk: int | None = None,
        use_checkpoint: bool | None = None,
    ) -> torch.Tensor:
        """Pool ``[N, S, D]`` spatial tokens into ``[N, K, D]``.

        Args:
            tokens: ``[N, S, D]``.  ``N`` is a batch of *independent* temporal steps -- for a
                single video this is its ``T``.  Must contain only real (non temporal-padding)
                steps: a fully-masked step would make softmax produce NaN, so temporal padding
                is applied *after* pooling, never before it.
            key_padding_mask: ``[N, S]`` bool, ``True`` marks a PAD spatial slot that must be
                excluded from attention.  ``None`` when every step has the same real ``S``,
                which is the normal case because ``S`` is constant within one video.
            time_chunk: split the ``N`` axis into chunks of this size.  Exact, not approximate.
            use_checkpoint: recompute each chunk in backward instead of storing its
                activations.  Parameter gradients are fully preserved (no ``no_grad`` /
                ``inference_mode`` / ``detach`` anywhere on this path).
        """
        if tokens.ndim != 3:
            raise ValueError(f"tokens must be [N, S, D], got {tuple(tokens.shape)}")
        if tokens.shape[-1] != self.dim:
            raise ValueError(f"tokens last dim must be {self.dim}, got {tokens.shape[-1]}")
        num_steps, num_spatial, _ = tokens.shape
        if num_steps == 0:
            return tokens.new_zeros((0, self.num_queries, self.dim), dtype=torch.float32)
        if num_spatial == 0:
            raise ValueError("tokens has S=0: a temporal step with no spatial token")
        if key_padding_mask is not None:
            if tuple(key_padding_mask.shape) != (num_steps, num_spatial):
                raise ValueError(
                    "key_padding_mask must be [N, S] matching tokens, got "
                    f"{tuple(key_padding_mask.shape)} vs {(num_steps, num_spatial)}"
                )
            fully_masked = key_padding_mask.all(dim=-1)
            if bool(fully_masked.any()):
                raise ValueError(
                    "key_padding_mask fully masks "
                    f"{int(fully_masked.sum())} temporal step(s); attention would be NaN. "
                    "Temporal padding must be applied after pooling, not before."
                )

        chunk = self.time_chunk if time_chunk is None else int(time_chunk)
        checkpointing = self.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)
        checkpointing = checkpointing and torch.is_grad_enabled() and self.training
        if chunk <= 0 or chunk >= num_steps:
            chunk = num_steps

        device_type = tokens.device.type
        autocast = device_type == "cuda" and self.compute_dtype != torch.float32
        outputs: list[torch.Tensor] = []
        for start in range(0, num_steps, chunk):
            stop = min(start + chunk, num_steps)
            piece = tokens[start:stop]
            if not autocast:
                # A BF16 backbone can feed FP32 pooler projections on the CPU.
                piece = piece.to(self.queries.dtype)
            mask_piece = None if key_padding_mask is None else key_padding_mask[start:stop]
            with torch.autocast(
                device_type=device_type,
                dtype=self.compute_dtype,
                enabled=autocast,
            ):
                if checkpointing:
                    outputs.append(
                        torch_checkpoint.checkpoint(
                            self._block, piece, mask_piece, use_reentrant=False
                        )
                    )
                else:
                    outputs.append(self._block(piece, mask_piece))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    # ------------------------------------------------- ragged batch entry point
    def pool_ragged_batch(
        self,
        videos: list[torch.Tensor],
        spatial_lengths: list[int] | None = None,
        time_chunk: int | None = None,
        use_checkpoint: bool | None = None,
        index_map: list[int] | torch.Tensor | None = None,
        pad_to_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool a ragged microbatch of videos, then pad only the *pooled* result.

        Each video is pooled at its own ``(T_i, S_i)`` -- we never materialise a
        ``[B, Tmax, Smax, 1024]`` raw-token tensor.  Padding is applied to the small
        ``[T, K, 1024]`` outputs.

        Args:
            videos: the ``U`` **distinct** visual objects of this microbatch, each
                ``[T_u, S_u, D]``, already on the target device.
            spatial_lengths: optional real ``S_u`` per object, when an object tensor is itself
                spatially padded.  ``None`` (normal case) means every row is real.
            index_map: ``[B]`` mapping each record of the microbatch to its slot in ``videos``.
                ``None`` means ``videos`` is already one-per-record (U == B, identity).

                Records that reference the same object are pooled **once** and the resulting
                activation is shared.  This is exact, not an approximation: the pooler is
                text-independent, so two queries over the same video have bit-identical pooled
                output, and autograd accumulates both records' gradients into the shared
                activation.  The sharing lives strictly inside one forward/backward -- no
                pooled output or autograd graph is ever reused across optimizer steps.

        Returns:
            ``pooled``  ``[B, Tmax, K, D]`` (float32; padding rows are zero)
            ``mask``    ``[B, Tmax]`` bool, ``True`` = real temporal token.  This is the
                        ``T``-length mask the grounding head must use -- never ``T*K``.
        """
        if not videos:
            raise ValueError("pool_ragged_batch received an empty batch")
        unique_pooled: list[torch.Tensor] = []
        for index, video in enumerate(videos):
            if video.ndim != 3:
                raise ValueError(
                    f"video {index} must be [T, S, D], got {tuple(video.shape)}"
                )
            key_padding_mask = None
            if spatial_lengths is not None:
                real = int(spatial_lengths[index])
                if real < video.shape[1]:
                    key_padding_mask = torch.ones(
                        video.shape[0], video.shape[1],
                        dtype=torch.bool, device=video.device,
                    )
                    key_padding_mask[:, :real] = False
                elif real > video.shape[1]:
                    raise ValueError(
                        f"video {index} declares S={real} > tensor S={video.shape[1]}"
                    )
            unique_pooled.append(
                self.forward(
                    video,
                    key_padding_mask=key_padding_mask,
                    time_chunk=time_chunk,
                    use_checkpoint=use_checkpoint,
                )
            )

        if index_map is None:
            slots = list(range(len(unique_pooled)))
        else:
            slots = [int(value) for value in (
                index_map.tolist() if torch.is_tensor(index_map) else index_map
            )]
            if not slots:
                raise ValueError("index_map is empty")
            if min(slots) < 0 or max(slots) >= len(unique_pooled):
                raise ValueError(
                    f"index_map values must be in [0, {len(unique_pooled) - 1}], "
                    f"got range [{min(slots)}, {max(slots)}]"
                )
            if len(set(slots)) != len(unique_pooled):
                raise ValueError(
                    f"index_map references {len(set(slots))} of {len(unique_pooled)} "
                    "supplied objects; every object must be used at least once"
                )

        batch = len(slots)
        max_steps = max(unique_pooled[slot].shape[0] for slot in slots)
        if pad_to_steps is not None:
            if int(pad_to_steps) < max_steps:
                raise ValueError("pad_to_steps cannot truncate a real video")
            max_steps = int(pad_to_steps)
        reference = unique_pooled[0]
        pooled = reference.new_zeros((batch, max_steps, self.num_queries, self.dim))
        mask = torch.zeros((batch, max_steps), dtype=torch.bool, device=reference.device)
        for position, slot in enumerate(slots):
            item = unique_pooled[slot]
            steps = item.shape[0]
            pooled[position, :steps] = item
            mask[position, :steps] = True
        return pooled, mask


def flatten_pooled_to_lm(
    pooled: torch.Tensor,
    temporal_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, T, K, D] -> [B, T*K, D]`` in t-major / k-minor order, plus the LM visual mask.

    ``reshape`` on a contiguous ``[B, T, K, D]`` walks K fastest, which *is* t-major /
    k-minor: ``(t0k0, t0k1, ..., t0k{K-1}, t1k0, ...)``.  The ``[B, T]`` temporal mask is
    repeated ``K`` times **per temporal token** (``repeat_interleave``, not ``repeat``) so
    element ``t*K + k`` of the flattened mask corresponds to temporal token ``t``.
    """
    if pooled.ndim != 4:
        raise ValueError(f"pooled must be [B, T, K, D], got {tuple(pooled.shape)}")
    batch, steps, queries, dim = pooled.shape
    if tuple(temporal_mask.shape) != (batch, steps):
        raise ValueError(
            f"temporal_mask must be [B, T]={(batch, steps)}, got {tuple(temporal_mask.shape)}"
        )
    lm_tokens = pooled.reshape(batch, steps * queries, dim)
    lm_mask = temporal_mask.repeat_interleave(queries, dim=1)
    return lm_tokens, lm_mask


def unflatten_lm_to_temporal(
    lm_hidden: torch.Tensor,
    num_steps: int,
    num_queries: int,
) -> torch.Tensor:
    """``[B, T*K, D] -> [B, T, D]``: restore ``[B, T, K, D]`` then mean over K.

    For K=1 the mean is the identity.  The K spatial tokens must all pass *through* the LM --
    this reduction happens strictly on the LM's output, never on its input.
    """
    if lm_hidden.ndim != 3:
        raise ValueError(f"lm_hidden must be [B, T*K, D], got {tuple(lm_hidden.shape)}")
    batch, length, dim = lm_hidden.shape
    if length != num_steps * num_queries:
        raise ValueError(
            f"lm_hidden length {length} != T*K = {num_steps}*{num_queries}"
        )
    return lm_hidden.reshape(batch, num_steps, num_queries, dim).mean(dim=2)
