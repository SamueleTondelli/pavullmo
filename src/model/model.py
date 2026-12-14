import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

from config import ModelConfig

CANON_KERNEL_SIZE = 4

_COMPILED_FLEX_ATTENTION: Any | None = None
_COMPILED_CREATE_BLOCK_MASK: Any | None = None


def _run_flex_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    block_mask: BlockMask,
    enable_gqa: bool,
) -> torch.Tensor:
    """Call flex_attention directly when tracing, or via a cached compiled kernel eagerly."""
    if torch.compiler.is_compiling():
        return flex_attention(query, key, value, block_mask=block_mask, enable_gqa=enable_gqa)
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTENTION(
        query, key, value, block_mask=block_mask, enable_gqa=enable_gqa,
    )


def _create_doc_block_mask(
    doc_ids: torch.Tensor,
) -> BlockMask:
    batch_size, seq_len = doc_ids.shape

    def doc_causal_mask(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

    return create_block_mask(
        doc_causal_mask,
        B=batch_size,
        H=None,
        Q_LEN=seq_len,
        KV_LEN=seq_len,
        device=doc_ids.device,
    )


def compute_doc_ids_and_positions(
    input_ids: torch.Tensor,
    bos_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign monotonically increasing document IDs and 0-based per-document positions.

    Position 0 always starts document 0; each subsequent BOS token starts a new
    document and resets its RoPE position to 0.
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    is_doc_start = input_ids == bos_id
    is_doc_start = is_doc_start.clone()
    is_doc_start[:, 0] = False
    doc_ids = is_doc_start.to(torch.int32).cumsum(dim=1)

    idx = (
        torch.arange(seq_len, device=device, dtype=torch.int64)
        .unsqueeze(0)
        .expand(batch_size, -1)
    )
    start_mask = is_doc_start.clone()
    start_mask[:, 0] = True
    doc_starts = torch.where(start_mask, idx, 0).cummax(dim=1).values
    position_ids = idx - doc_starts
    return doc_ids, position_ids


def build_intra_doc_mask(
    doc_ids: torch.Tensor,
    *,
    use_flex: bool,
) -> tuple[BlockMask | None, torch.Tensor | None]:
    """Build either a block-sparse FlexAttention BlockMask (CUDA) or dense boolean SDPA mask."""
    batch_size, seq_len = doc_ids.shape
    if use_flex:
        if torch.compiler.is_compiling():
            block_mask = _create_doc_block_mask(doc_ids)
        else:
            global _COMPILED_CREATE_BLOCK_MASK
            if _COMPILED_CREATE_BLOCK_MASK is None:
                _COMPILED_CREATE_BLOCK_MASK = torch.compile(_create_doc_block_mask)
            block_mask = _COMPILED_CREATE_BLOCK_MASK(doc_ids)
        return block_mask, None

    positions = torch.arange(seq_len, device=doc_ids.device)
    causal = positions.unsqueeze(1) >= positions.unsqueeze(0)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    return None, (same_doc & causal.unsqueeze(0)).unsqueeze(1)


class CausalDepthwiseConv(nn.Conv1d):
    """Residual causal depthwise convolution using causal-conv1d on CUDA.

    Retain Conv1d's parameter layout and initialization for existing checkpoints.
    CPU inputs and kernel sizes/dtypes unsupported by the CUDA kernel use Conv1d.
    """

    def __init__(self, channels: int, kernel_size: int = CANON_KERNEL_SIZE):
        if channels <= 0:
            raise ValueError("channels must be positive")
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")
        super().__init__(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            groups=channels,
            padding=kernel_size - 1,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Canon input must have shape [batch, sequence, channels]")
        if x.size(-1) != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} channels, got {x.size(-1)}"
            )

        inputs = x.transpose(1, 2)
        supported_dtypes = (torch.float32, torch.float16, torch.bfloat16)
        if (
            x.is_cuda
            and self.kernel_size[0] in (2, 3, 4)
            and x.dtype in supported_dtypes
            and self.weight.dtype in supported_dtypes
        ):
            # Import only on CUDA so CPU use needs no CUDA extension installed.
            from causal_conv1d import causal_conv1d_fn

            # The custom op does not autocast itself. Keep parameters in FP32
            # while computing with the activation dtype selected by training.
            if torch.is_autocast_enabled("cuda"):
                inputs = inputs.to(torch.get_autocast_dtype("cuda"))
            # PyTorch 2.9 cannot trace the package's mutable custom op with a
            # noncontiguous output. Its output inherits the input's layout.
            # The eager channel-last kernel also needs alignment to 8.
            if torch.compiler.is_compiling() or (
                inputs.stride(1) == 1
                and inputs.stride(2) > 1
                and (
                    self.in_channels % 8 != 0
                    or inputs.stride(0) % 8 != 0
                    or inputs.stride(2) % 8 != 0
                )
            ):
                inputs = inputs.contiguous()
            convolved = causal_conv1d_fn(
                inputs, self.weight.squeeze(1), bias=None, activation=None
            )
        else:
            # Conv1d pads both sides; truncation keeps only causal outputs.
            convolved = super().forward(inputs)[..., :x.size(1)]
        convolved = convolved.transpose(1, 2)
        return x + convolved


class CanonLayer(CausalDepthwiseConv):
    """Canon-A/C operate on the residual embedding width."""

    def __init__(self, config: ModelConfig):
        super().__init__(config.embed_dim, config.canon_kernel_size)


class CanonAttentionLayer(CausalDepthwiseConv):
    """Canon-B operates on concatenated Q, K and V projections."""

    def __init__(self, config: ModelConfig):
        kv_heads = config.num_kv_heads or config.attn_heads
        kv_dimension = kv_heads * (config.embed_dim // config.attn_heads)
        super().__init__(config.embed_dim + 2 * kv_dimension, config.canon_kernel_size)


class CanonFFNLayer(CausalDepthwiseConv):
    """Canon-D operates on concatenated gate and up projections."""

    def __init__(self, config: ModelConfig):
        super().__init__(2 * config.ffn_dim, config.canon_kernel_size)


def _rope_frequencies(config: ModelConfig, head_dim: int) -> tuple[torch.Tensor, float]:
    """Return one frequency per rotary pair and the multiplier for each of Q and K."""
    inv_freq = config.rope_base ** (
        -torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    )
    scaling = config.rope_scaling
    if scaling.kind == "none":
        return inv_freq, 1.0
    factor = config.seq_len / scaling.original_seq_len
    if scaling.kind == "linear":
        return inv_freq / factor, 1.0

    # YaRN (arXiv:2309.00071). Keep fast pairs unchanged and interpolate
    # slow pairs, blending linearly between the two rotation thresholds.
    def pair_index(rotations: float) -> float:
        return head_dim * math.log(scaling.original_seq_len / (2 * math.pi * rotations)) / (
            2 * math.log(config.rope_base)
        )

    low = max(0, math.floor(pair_index(scaling.beta_fast)))
    high = math.ceil(pair_index(scaling.beta_slow))
    pairs = torch.arange(head_dim // 2, dtype=torch.float32)
    if high <= 0:
        ramp = torch.ones_like(pairs)
    else:
        ramp = ((pairs - low) / (high - low)).clamp(0, 1)
    attention_factor = scaling.attention_factor
    if attention_factor == "auto":
        attention_factor = 1.0 + 0.1 * math.log(factor)
    return torch.lerp(inv_freq, inv_freq / factor, ramp), attention_factor


class RoPE(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        seq_len = config.seq_len
        head_dim = config.embed_dim // config.attn_heads
        self.seq_len = seq_len
        self.head_dim = head_dim

        inv_freq, attention_factor = _rope_frequencies(config, head_dim)

        positions = torch.arange(seq_len, dtype=torch.float32)
        # [seq_len, head_dim / 2]
        angles = torch.outer(positions, inv_freq)

        # Repeat each angle for the two dimensions in a pair.
        # [seq_len, head_dim]
        angles = torch.repeat_interleave(angles, 2, dim=-1)

        cos = angles.cos()
        sin = angles.sin()
        if attention_factor != 1.0:
            cos.mul_(attention_factor)
            sin.mul_(attention_factor)

        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError("RoPE input must have at least two dimensions")
        if x.size(-1) != self.head_dim:
            raise ValueError(
                f"expected head dimension {self.head_dim}, got {x.size(-1)}"
            )

        sequence_length = x.size(-2)
        if sequence_length > self.seq_len:
            raise ValueError(
                f"sequence length {sequence_length} exceeds RoPE limit {self.seq_len}"
            )

        if position_ids is None:
            # Add leading singleton dimensions so the cache broadcasts over batches
            # and attention heads. Casting avoids promoting fp16/bf16 activations to fp32.
            cos = self.rope_cos[:sequence_length].to(dtype=x.dtype)
            sin = self.rope_sin[:sequence_length].to(dtype=x.dtype)
            for _ in range(x.ndim - 2):
                cos = cos.unsqueeze(0)
                sin = sin.unsqueeze(0)
        else:
            cos = self.rope_cos[position_ids].to(dtype=x.dtype)
            sin = self.rope_sin[position_ids].to(dtype=x.dtype)
            if x.ndim == 4:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)

        return x * cos + self._rotate_half(x) * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        num_heads = config.attn_heads
        embed_dimension = config.embed_dim
        bias = config.attn_bias
        head_dim = embed_dimension // num_heads
        num_kv_heads = config.num_kv_heads or num_heads
        kv_dimension = num_kv_heads * head_dim
        self.rope = RoPE(config)
        self.q_norm = nn.RMSNorm(head_dim) if config.qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(head_dim) if config.qk_norm else nn.Identity()
        self.split_qkv_projections = config.split_qkv_projections
        if config.split_qkv_projections:
            self.q_proj = nn.Linear(embed_dimension, embed_dimension, bias=bias)
            self.k_proj = nn.Linear(embed_dimension, kv_dimension, bias=bias)
            self.v_proj = nn.Linear(embed_dimension, kv_dimension, bias=bias)
        else:
            # Preserve the original parameter layout and checkpoint keys.
            self.c_attn = nn.Linear(embed_dimension, embed_dimension + 2 * kv_dimension, bias=bias)
        # output projection
        self.c_proj = nn.Linear(embed_dimension, embed_dimension, bias=bias)
        # regularization
        self.dropout = config.dropout
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.kv_dimension = kv_dimension
        self.embed_dimension = embed_dimension

        self.cb = CanonAttentionLayer(config) if config.canon_layers else None

    def project_qkv(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute normalized, Canon-B mixed (when enabled), and RoPE-rotated Q, K, V."""
        if self.split_qkv_projections:
            qkv_weight = torch.cat(
                [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0
            )
            qkv_bias = (
                None
                if self.q_proj.bias is None
                else torch.cat(
                    [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias], dim=0
                )
            )
            query_projected = F.linear(x, qkv_weight, qkv_bias)
        else:
            query_projected = self.c_attn(x)

        batch_size = query_projected.size(0)
        sequence_length = query_projected.size(1)
        head_dim = self.embed_dimension // self.num_heads

        query, key, value = query_projected.split(
            (self.embed_dimension, self.kv_dimension, self.kv_dimension), dim=-1,
        )
        query = query.view(
            batch_size, sequence_length, self.num_heads, head_dim
        ).transpose(1, 2)
        key = key.view(
            batch_size, sequence_length, self.num_kv_heads, head_dim
        ).transpose(1, 2)

        query = self.q_norm(query)
        key = self.k_norm(key)

        if self.cb is not None:
            # Canon-B acts jointly on the normalized Q, K, and V projections.
            # Move Q/K back to dimension-last before applying the sequence mixer.
            projected = torch.cat(
                [
                    query.transpose(1, 2).reshape(
                        batch_size, sequence_length, self.embed_dimension
                    ),
                    key.transpose(1, 2).reshape(
                        batch_size, sequence_length, self.kv_dimension
                    ),
                    value,
                ],
                dim=-1,
            )
            query, key, value = self.cb(projected).split(
                (self.embed_dimension, self.kv_dimension, self.kv_dimension), dim=-1,
            )
            query = query.view(
                batch_size, sequence_length, self.num_heads, head_dim
            ).transpose(1, 2)
            key = key.view(
                batch_size, sequence_length, self.num_kv_heads, head_dim
            ).transpose(1, 2)

        value = value.view(
            batch_size, sequence_length, self.num_kv_heads, head_dim
        ).transpose(1, 2)
        query = self.rope(query, position_ids=position_ids)
        key = self.rope(key, position_ids=position_ids)
        return query, key, value

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size = x.size(0)
        query, key, value = self.project_qkv(x, position_ids=position_ids)

        if self.training:
            dropout = self.dropout
        else:
            dropout = 0.0

        enable_gqa = self.num_kv_heads != self.num_heads
        if block_mask is not None:
            y = _run_flex_attention(
                query, key, value, block_mask=block_mask, enable_gqa=enable_gqa,
            )
        elif attn_mask is not None:
            y = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout,
                is_causal=False,
                enable_gqa=enable_gqa,
            )
        else:
            y = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=None,
                dropout_p=dropout,
                is_causal=True,
                enable_gqa=enable_gqa,
            )
        y = y.transpose(1, 2).reshape(batch_size, -1, self.embed_dimension)
        return self.c_proj(y)


class SwiGLUFFN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.embed_dim
        hidden_dim = config.ffn_dim
        self.w1 = nn.Linear(dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, dim)
        self.w3 = nn.Linear(dim, hidden_dim)
        self.cd = CanonFFNLayer(config) if config.canon_layers else None

    def forward(self, x):
        gate = self.w1(x)
        up = self.w3(x)
        if self.cd is not None:
            cat = torch.cat([gate, up], dim=-1)
            gate, up = self.cd(cat).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        embed_dim = config.embed_dim
        self.embed_dim = embed_dim
        self.attn_norm = nn.RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(config)
        self.attn_dropout = nn.Dropout(config.dropout)

        self.ffn_norm = nn.RMSNorm(embed_dim)
        self.ffn = SwiGLUFFN(config)
        self.ffn_dropout = nn.Dropout(config.dropout)

        self.canon_layers = config.canon_layers
        if config.canon_layers:
            self.ca = CanonLayer(config)
            self.cc = CanonLayer(config)

    def attn_residual(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.attn_norm(x)
        if self.canon_layers:
            x = self.ca(x)
        x = self.attn(
            x, position_ids=position_ids, block_mask=block_mask, attn_mask=attn_mask,
        )
        return self.attn_dropout(x)

    def ffn_residual(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn_norm(x)
        if self.canon_layers:
            x = self.cc(x)
        x = self.ffn(x)
        return self.ffn_dropout(x)

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn_residual(
            x, position_ids=position_ids, block_mask=block_mask, attn_mask=attn_mask,
        )
        return x + self.ffn_residual(x)


def _can_activation_checkpoint(tensor: torch.Tensor) -> bool:
    if not torch.is_grad_enabled():
        return False
    if torch.compiler.is_compiling():
        return True
    return (
        torch._C._functorch.maybe_current_level() is None
        and not torch._C._functorch.is_functorch_wrapped_tensor(tensor)
    )


class BlockAttnResGate(nn.Module):
    """Depth-wise softmax gate over completed block summaries and current partial sum."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.key_norm = nn.RMSNorm(embed_dim)
        self.query = nn.Parameter(torch.zeros(embed_dim))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.key_norm.reset_parameters()
        nn.init.zeros_(self.query)

    def _forward_impl(self, *sources: torch.Tensor) -> torch.Tensor:
        out_dtype = sources[0].dtype
        query = self.query.to(dtype=out_dtype)
        logits = torch.stack(
            [torch.matmul(self.key_norm(src), query).float() for src in sources],
            dim=0,
        )
        alpha = F.softmax(logits, dim=0).to(dtype=out_dtype)
        out = alpha[0].unsqueeze(-1) * sources[0]
        for idx in range(1, len(sources)):
            out = out + alpha[idx].unsqueeze(-1) * sources[idx]
        return out

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        if len(sources) == 1:
            if torch.is_grad_enabled():
                zero_touch = (self.query.sum() + self.key_norm.weight.sum()).to(
                    dtype=sources[0].dtype
                ) * 0.0
                return sources[0] + zero_touch
            return sources[0]
        if self.training and _can_activation_checkpoint(sources[0]):
            return checkpoint(self._forward_impl, *sources, use_reentrant=False)
        return self._forward_impl(*sources)


def sinkhorn_knopp(logits: torch.Tensor, iters: int) -> torch.Tensor:
    """Project mixing logits onto the Birkhoff polytope via Sinkhorn-Knopp normalization."""
    log_alpha = logits.float()
    mat = torch.exp(log_alpha - log_alpha.amax(dim=(-2, -1), keepdim=True))
    for _ in range(iters):
        mat = mat / mat.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mat = mat / mat.sum(dim=-2, keepdim=True).clamp_min(1e-12)
    return mat


class MHCSublayer(nn.Module):
    """Manifold-Constrained Hyper-Connection residual mixer (arXiv:2512.24880)."""

    def __init__(self, embed_dim: int, streams: int, sinkhorn_iters: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.streams = streams
        self.sinkhorn_iters = sinkhorn_iters
        flat_dim = streams * embed_dim
        self.norm = nn.RMSNorm(flat_dim)
        self.phi_pre = nn.Linear(flat_dim, streams, bias=False)
        self.phi_post = nn.Linear(flat_dim, streams, bias=False)
        self.phi_res = nn.Linear(flat_dim, streams * streams, bias=False)
        self.alpha_pre = nn.Parameter(torch.full((), 0.01))
        self.alpha_post = nn.Parameter(torch.full((), 0.01))
        self.alpha_res = nn.Parameter(torch.full((), 0.01))
        self.b_pre = nn.Parameter(torch.empty(streams))
        self.b_post = nn.Parameter(torch.empty(streams))
        self.b_res = nn.Parameter(torch.empty(streams, streams))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.norm.reset_parameters()
        for proj in (self.phi_pre, self.phi_post, self.phi_res):
            nn.init.normal_(proj.weight, mean=0.0, std=0.01)
        self.alpha_pre.fill_(0.01)
        self.alpha_post.fill_(0.01)
        self.alpha_res.fill_(0.01)
        init_pre = math.log(1.0 / max(self.streams - 1, 1)) if self.streams > 1 else 0.0
        self.b_pre.fill_(init_pre)
        self.b_post.zero_()
        self.b_res.copy_(4.0 * torch.eye(self.streams, device=self.b_res.device, dtype=self.b_res.dtype))

    def _compute_mixing(
        self,
        x_streams: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, n_streams, embed_dim = x_streams.shape
        flat = self.norm(x_streams.reshape(batch_size, seq_len, n_streams * embed_dim))
        h_pre = torch.sigmoid(self.alpha_pre * self.phi_pre(flat) + self.b_pre)
        h_post = 2.0 * torch.sigmoid(self.alpha_post * self.phi_post(flat) + self.b_post)
        h_res_logits = (self.alpha_res * self.phi_res(flat)).view(
            batch_size, seq_len, n_streams, n_streams,
        ) + self.b_res
        h_res = sinkhorn_knopp(h_res_logits, self.sinkhorn_iters).to(dtype=x_streams.dtype)
        h_in = torch.einsum("bsn,bsnd->bsd", h_pre.to(dtype=x_streams.dtype), x_streams)
        return h_in, h_res, h_post.to(dtype=x_streams.dtype)

    def forward(
        self,
        x_streams: torch.Tensor,
        sublayer_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if self.training and _can_activation_checkpoint(x_streams):
            h_in, h_res, h_post = checkpoint(self._compute_mixing, x_streams, use_reentrant=False)
        else:
            h_in, h_res, h_post = self._compute_mixing(x_streams)
        delta = sublayer_fn(h_in)
        x_res = torch.einsum("bsij,bsjd->bsid", h_res, x_streams)
        return x_res + torch.einsum("bsn,bsd->bsnd", h_post.to(dtype=delta.dtype), delta)


class DecoderTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = ModelConfig.model_validate(
            config.to_dict(), context={"warn_unknown_config": False},
        )
        config = self.config
        self.initialization = config.initialization
        self.initialization_std = config.initialization_std
        self.n_blocks = config.n_blocks
        self.residual_kind = config.residual_kind
        self.embeddings = nn.Embedding(config.vocab_size, config.embed_dim)
        self.layers = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_blocks)
        )
        if config.residual_kind == "block_attnres":
            self.attnres_attn_gates = nn.ModuleList(
                BlockAttnResGate(config.embed_dim) for _ in range(config.n_blocks)
            )
            self.attnres_ffn_gates = nn.ModuleList(
                BlockAttnResGate(config.embed_dim) for _ in range(config.n_blocks)
            )
            self.attnres_final_gate = BlockAttnResGate(config.embed_dim)
        elif config.residual_kind == "mhc":
            self.mhc_attn_layers = nn.ModuleList(
                MHCSublayer(config.embed_dim, config.mhc_streams, config.mhc_sinkhorn_iters)
                for _ in range(config.n_blocks)
            )
            self.mhc_ffn_layers = nn.ModuleList(
                MHCSublayer(config.embed_dim, config.mhc_streams, config.mhc_sinkhorn_iters)
                for _ in range(config.n_blocks)
            )
        self.norm = nn.RMSNorm(config.embed_dim)

        if config.initialization != "pytorch_default":
            self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Apply the configured transformer initialization recipe."""

        if self.initialization == "pytorch_default":
            for module in self.modules():
                if module is not self and hasattr(module, "reset_parameters"):
                    module.reset_parameters()
            return

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=self.initialization_std,
                )
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                module.reset_parameters()

        # Canon layers intentionally retain Conv1d's default fan-in
        # initialization instead of the transformer's linear-layer std.

        if self.initialization == "gpt_scaled":
            residual_std = self.initialization_std / (2 * self.n_blocks) ** 0.5
            for layer in self.layers:
                nn.init.normal_(layer.attn.c_proj.weight, mean=0.0, std=residual_std)
                nn.init.normal_(layer.ffn.w2.weight, mean=0.0, std=residual_std)

        # Preserve specialized zero/identity/manifold initialization for residual mixers.
        for module in self.modules():
            if isinstance(module, (BlockAttnResGate, MHCSublayer)):
                module.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embeddings(x)
        if self.residual_kind == "standard":
            for layer in self.layers:
                x = layer(
                    x, position_ids=position_ids, block_mask=block_mask, attn_mask=attn_mask,
                )
        elif self.residual_kind == "block_attnres":
            num_blocks = min(self.config.attnres_blocks, self.n_blocks)
            block_end = {
                math.ceil((b + 1) * self.n_blocks / num_blocks) - 1
                for b in range(num_blocks)
            }
            blocks: list[torch.Tensor] = [x]
            partial: torch.Tensor | None = None
            for layer_idx, layer in enumerate(self.layers):
                sources = blocks if partial is None else [*blocks, partial]
                h_attn = self.attnres_attn_gates[layer_idx](sources)
                delta_attn = layer.attn_residual(
                    h_attn, position_ids=position_ids, block_mask=block_mask, attn_mask=attn_mask,
                )
                partial = delta_attn if partial is None else partial + delta_attn

                h_ffn = self.attnres_ffn_gates[layer_idx]([*blocks, partial])
                delta_ffn = layer.ffn_residual(h_ffn)
                partial = partial + delta_ffn

                if layer_idx in block_end:
                    blocks.append(partial)
                    partial = None
            final_sources = blocks if partial is None else [*blocks, partial]
            x = self.attnres_final_gate(final_sources)
        elif self.residual_kind == "mhc":
            streams = (
                x.unsqueeze(-2)
                .expand(-1, -1, self.config.mhc_streams, -1)
                .contiguous()
            )
            for layer_idx, layer in enumerate(self.layers):
                streams = self.mhc_attn_layers[layer_idx](
                    streams,
                    lambda h, _layer=layer: _layer.attn_residual(
                        h, position_ids=position_ids, block_mask=block_mask, attn_mask=attn_mask,
                    ),
                )
                streams = self.mhc_ffn_layers[layer_idx](streams, layer.ffn_residual)
            x = streams.mean(dim=-2)
        else:
            raise ValueError(f"unsupported residual_kind: {self.residual_kind!r}")
        x = self.norm(x)
        return F.linear(x, self.embeddings.weight, bias=None)
