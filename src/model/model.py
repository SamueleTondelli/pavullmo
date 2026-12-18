import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from config import ModelConfig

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
        self.register_buffer("rope_cos_bf16", cos.to(torch.bfloat16), persistent=False)
        self.register_buffer("rope_sin_bf16", sin.to(torch.bfloat16), persistent=False)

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

        # Reuse pre-cast BF16 tables on the training hot path to avoid per-layer casts.
        if position_ids is None:
            if x.dtype == torch.bfloat16:
                cos = self.rope_cos_bf16[:sequence_length]
                sin = self.rope_sin_bf16[:sequence_length]
            elif x.dtype == self.rope_cos.dtype:
                cos = self.rope_cos[:sequence_length]
                sin = self.rope_sin[:sequence_length]
            else:
                cos = self.rope_cos[:sequence_length].to(dtype=x.dtype)
                sin = self.rope_sin[:sequence_length].to(dtype=x.dtype)
            shape = (*((1,) * (x.ndim - 2)), sequence_length, self.head_dim)
            cos = cos.view(shape)
            sin = sin.view(shape)
        else:
            if x.dtype == torch.bfloat16:
                cos = self.rope_cos_bf16[position_ids]
                sin = self.rope_sin_bf16[position_ids]
            elif x.dtype == self.rope_cos.dtype:
                cos = self.rope_cos[position_ids]
                sin = self.rope_sin[position_ids]
            else:
                cos = self.rope_cos[position_ids].to(dtype=x.dtype)
                sin = self.rope_sin[position_ids].to(dtype=x.dtype)
            if x.ndim == 4:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)

        return x * cos + self._rotate_half(x) * sin


class StaticKVCache:
    """Pre-allocated static key/value cache for CUDA-graph-friendly autoregressive decoding."""

    def __init__(
        self,
        *,
        n_blocks: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.n_blocks = n_blocks
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k: list[torch.Tensor] = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_blocks)
        ]
        self.v: list[torch.Tensor] = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_blocks)
        ]
        self.pos_range: torch.Tensor = torch.arange(
            max_seq_len, device=device, dtype=torch.int64
        ).view(1, 1, 1, max_seq_len)

    @classmethod
    def for_model(
        cls,
        model: "DecoderTransformer",
        *,
        batch_size: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "StaticKVCache":
        """Allocate a static KV cache sized to the given DecoderTransformer."""
        cfg = model.config
        if device is None:
            device = model.embeddings.weight.device
        if dtype is None:
            if device.type == "cuda" and torch.cuda.is_bf16_supported():
                dtype = torch.bfloat16
            else:
                dtype = model.embeddings.weight.dtype
        num_kv_heads = cfg.num_kv_heads or cfg.attn_heads
        head_dim = cfg.embed_dim // cfg.attn_heads
        return cls(
            n_blocks=cfg.n_blocks,
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            max_seq_len=cfg.seq_len,
            head_dim=head_dim,
            device=device,
            dtype=dtype,
        )

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        cache_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write key/value slices at `cache_pos` and return the full layer buffers."""
        k_buf = self.k[layer_idx]
        v_buf = self.v[layer_idx]
        if k_new.dtype != k_buf.dtype:
            k_new = k_new.to(dtype=k_buf.dtype)
        if v_new.dtype != v_buf.dtype:
            v_new = v_new.to(dtype=v_buf.dtype)
        k_buf.index_copy_(2, cache_pos, k_new)
        v_buf.index_copy_(2, cache_pos, v_new)
        return k_buf, v_buf

    def reset(self) -> None:
        """Zero all cached key and value buffers in-place."""
        for k_buf, v_buf in zip(self.k, self.v):
            k_buf.zero_()
            v_buf.zero_()


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, *, rope: RoPE | None = None):
        super().__init__()
        num_heads = config.attn_heads
        embed_dimension = config.embed_dim
        bias = config.attn_bias
        head_dim = embed_dimension // num_heads
        num_kv_heads = config.num_kv_heads or num_heads
        kv_dimension = num_kv_heads * head_dim
        self.rope = rope if rope is not None else RoPE(config)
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

    def project_qkv(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute normalized and RoPE-rotated Q, K, V."""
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
        value = value.view(
            batch_size, sequence_length, self.num_kv_heads, head_dim
        ).transpose(1, 2)

        query = self.q_norm(query)
        key = self.k_norm(key)

        query = self.rope(query, position_ids=position_ids)
        key = self.rope(key, position_ids=position_ids)
        # Under BF16 autocast with FP32 RMSNorm weights, q_norm/k_norm can promote
        # query and key to FP32 while value stays BF16; flex_attention requires
        # matching Q/K/V dtypes.
        if query.dtype != value.dtype:
            query = query.to(dtype=value.dtype)
        if key.dtype != value.dtype:
            key = key.to(dtype=value.dtype)
        return query, key, value

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        batch_size = x.size(0)
        query, key, value = self.project_qkv(x, position_ids=position_ids)

        if self.training:
            dropout = self.dropout
        else:
            dropout = 0.0

        enable_gqa = self.num_kv_heads != self.num_heads
        if kv_cache is not None:
            if cache_pos is None:
                raise ValueError("cache_pos is required when kv_cache is provided")
            k_full, v_full = kv_cache.update(layer_idx, key, value, cache_pos)
            if attn_mask is not None:
                if query.dtype != k_full.dtype:
                    query = query.to(dtype=k_full.dtype)
                y = F.scaled_dot_product_attention(
                    query,
                    k_full,
                    v_full,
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
        elif block_mask is not None:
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
        bias = config.ffn_bias
        self.w1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.w2 = nn.Linear(hidden_dim, dim, bias=bias)
        self.w3 = nn.Linear(dim, hidden_dim, bias=bias)

    def forward(self, x):
        w13_weight = torch.cat([self.w1.weight, self.w3.weight], dim=0)
        w13_bias = (
            None
            if self.w1.bias is None
            else torch.cat([self.w1.bias, self.w3.bias], dim=0)
        )
        gate, up = F.linear(x, w13_weight, w13_bias).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, *, rope: RoPE | None = None):
        super().__init__()
        embed_dim = config.embed_dim
        self.embed_dim = embed_dim
        self.attn_norm = nn.RMSNorm(embed_dim)
        self.attn = CausalSelfAttention(config, rope=rope)
        self.post_attn_norm = nn.RMSNorm(embed_dim) if config.peri_ln else nn.Identity()
        self.attn_dropout = nn.Dropout(config.dropout)

        self.ffn_norm = nn.RMSNorm(embed_dim)
        self.ffn = SwiGLUFFN(config)
        self.post_ffn_norm = nn.RMSNorm(embed_dim) if config.peri_ln else nn.Identity()
        self.ffn_dropout = nn.Dropout(config.dropout)
        if config.peri_ln and config.peri_ln_init == "gpt_scaled":
            post_norm_scale = 1.0 / (2 * config.n_blocks) ** 0.5
            with torch.no_grad():
                self.post_attn_norm.weight.fill_(post_norm_scale)
                self.post_ffn_norm.weight.fill_(post_norm_scale)

    def attn_residual(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        x = self.attn_norm(x)
        x = self.attn(
            x,
            position_ids=position_ids,
            block_mask=block_mask,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_pos=cache_pos,
            layer_idx=layer_idx,
        )
        x = self.post_attn_norm(x)
        return self.attn_dropout(x)

    def ffn_residual(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = self.post_ffn_norm(x)
        return self.ffn_dropout(x)

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn_residual(
            x,
            position_ids=position_ids,
            block_mask=block_mask,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_pos=cache_pos,
            layer_idx=layer_idx,
        )
        return x + self.ffn_residual(x)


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
        self.peri_ln_init = config.peri_ln_init
        self.embeddings = nn.Embedding(config.vocab_size, config.embed_dim)
        self.rope = RoPE(config)
        self.layers = nn.ModuleList(
            TransformerBlock(config, rope=self.rope) for _ in range(config.n_blocks)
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

        if self.initialization == "gpt_scaled":
            residual_std = self.initialization_std / (2 * self.n_blocks) ** 0.5
            for layer in self.layers:
                nn.init.normal_(layer.attn.c_proj.weight, mean=0.0, std=residual_std)
                nn.init.normal_(layer.ffn.w2.weight, mean=0.0, std=residual_std)

        if self.peri_ln_init == "gpt_scaled":
            post_norm_scale = 1.0 / (2 * self.n_blocks) ** 0.5
            for layer in self.layers:
                if isinstance(layer.post_attn_norm, nn.RMSNorm):
                    layer.post_attn_norm.weight.fill_(post_norm_scale)
                if isinstance(layer.post_ffn_norm, nn.RMSNorm):
                    layer.post_ffn_norm.weight.fill_(post_norm_scale)

    def forward_hidden(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: StaticKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if kv_cache is not None:
            if block_mask is not None:
                raise ValueError("block_mask cannot be combined with kv_cache")
            if cache_pos is None or cache_pos.ndim != 1 or cache_pos.numel() != x.size(1):
                raise ValueError(
                    "cache_pos must be a 1-D tensor matching the input sequence length"
                )
            if position_ids is None:
                position_ids = cache_pos.unsqueeze(0)
            if attn_mask is None:
                seq_len = x.size(1)
                if seq_len == 1:
                    # Keep 1-token decode free of .item() syncs for CUDA graph capture.
                    attn_mask = kv_cache.pos_range <= cache_pos.view(1, 1, 1, 1)
                else:
                    start = int(cache_pos[0].item())
                    end = int(cache_pos[-1].item())
                    if start < 0 or end >= kv_cache.max_seq_len:
                        raise ValueError(
                            f"cache_pos [{start}, {end}] out of bounds for max_seq_len={kv_cache.max_seq_len}"
                        )
                    if start > 0:
                        attn_mask = kv_cache.pos_range <= cache_pos.view(1, 1, seq_len, 1)

        x = self.embeddings(x)
        for idx, layer in enumerate(self.layers):
            x = layer(
                x,
                position_ids=position_ids,
                block_mask=block_mask,
                attn_mask=attn_mask,
                kv_cache=kv_cache,
                cache_pos=cache_pos,
                layer_idx=idx,
            )
        return self.norm(x)

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        block_mask: BlockMask | None = None,
        attn_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        kv_cache: StaticKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        hidden = self.forward_hidden(
            x,
            position_ids=position_ids,
            block_mask=block_mask,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_pos=cache_pos,
        )
        if last_token_only:
            hidden = hidden[:, -1:, :]
        if return_hidden:
            return hidden
        return F.linear(hidden, self.embeddings.weight, bias=None)
