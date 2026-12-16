import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> float:
    return (
        dim * math.log(max_position_embeddings / (num_rotations * 2.0 * math.pi))
    ) / (2.0 * math.log(base))


def _yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position_embeddings: int,
) -> tuple[int, int]:
    low = math.floor(
        _yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    )
    high = math.ceil(
        _yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    )
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(low: float, high: float, dim: int) -> torch.Tensor:
    if low == high:
        high += 0.001
    return torch.clamp(
        (torch.arange(dim, dtype=torch.float32) - low) / (high - low),
        0.0,
        1.0,
    )


class RoPE(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        seq_len = config.seq_len
        head_dim = config.embed_dim // config.attn_heads
        base = config.rope_base
        self.seq_len = seq_len
        self.head_dim = head_dim

        # pre-compute RoPE frequencies
        scaling = config.rope_scaling
        if scaling.kind == "yarn":
            scale = seq_len / scaling.original_seq_len
            pos_freqs = base ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
            )
            inv_freq_extrapolation = 1.0 / pos_freqs
            inv_freq_interpolation = 1.0 / (scale * pos_freqs)
            low, high = _yarn_find_correction_range(
                scaling.beta_fast,
                scaling.beta_slow,
                head_dim,
                base,
                scaling.original_seq_len,
            )
            extrapolation_factor = 1.0 - _yarn_linear_ramp_mask(
                low, high, head_dim // 2
            )
            inv_freq = (
                inv_freq_interpolation * (1.0 - extrapolation_factor)
                + inv_freq_extrapolation * extrapolation_factor
            )
            mscale = (
                (1.0 if scale <= 1.0 else 0.1 * math.log(scale) + 1.0)
                if scaling.attention_factor == "auto"
                else float(scaling.attention_factor)
            )
        else:
            inv_freq = base ** (
                -torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
            )
            mscale = 1.0

        positions = torch.arange(seq_len, dtype=torch.float32)
        # [seq_len, head_dim / 2]
        angles = torch.outer(positions, inv_freq)

        # Repeat each angle for the two dimensions in a pair.
        # [seq_len, head_dim]
        angles = torch.repeat_interleave(angles, 2, dim=-1)

        cos = angles.cos() * mscale
        sin = angles.sin() * mscale

        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("rope_cos_bf16", cos.to(torch.bfloat16), persistent=False)
        self.register_buffer("rope_sin_bf16", sin.to(torch.bfloat16), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def _select_cos_sin(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        # Reuse pre-cast BF16 tables on the training hot path to avoid per-layer casts.
        if dtype == torch.bfloat16:
            return self.rope_cos_bf16, self.rope_sin_bf16
        if dtype == self.rope_cos.dtype:
            return self.rope_cos, self.rope_sin
        return self.rope_cos.to(dtype=dtype), self.rope_sin.to(dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError("RoPE input must have at least two dimensions")
        if x.size(-1) != self.head_dim:
            raise ValueError(
                f"expected head dimension {self.head_dim}, got {x.size(-1)}"
            )

        sequence_length = x.size(-2)
        cos_table, sin_table = self._select_cos_sin(x.dtype)

        if position_ids is not None:
            if position_ids.numel() > 0:
                min_pos = int(position_ids.min().item())
                max_pos = int(position_ids.max().item())
                if min_pos < 0 or max_pos >= self.seq_len:
                    raise ValueError(
                        f"position_ids [{min_pos}, {max_pos}] outside RoPE limit {self.seq_len}"
                    )
            cos = cos_table[position_ids]
            sin = sin_table[position_ids]
            if x.ndim >= 3 and position_ids.ndim == 2 and x.size(0) == position_ids.size(0):
                shape = (position_ids.size(0), *((1,) * (x.ndim - 3)), sequence_length, self.head_dim)
            else:
                shape = (*((1,) * (x.ndim - cos.ndim)), *cos.shape)
            cos = cos.view(shape)
            sin = sin.view(shape)
            return x * cos + self._rotate_half(x) * sin

        if position_offset < 0:
            raise ValueError(f"position_offset must be non-negative, got {position_offset}")
        if position_offset + sequence_length > self.seq_len:
            raise ValueError(
                f"sequence length {position_offset + sequence_length} exceeds RoPE limit {self.seq_len}"
            )

        cos = cos_table[position_offset : position_offset + sequence_length]
        sin = sin_table[position_offset : position_offset + sequence_length]

        shape = (*((1,) * (x.ndim - 2)), sequence_length, self.head_dim)
        cos = cos.view(shape)
        sin = sin.view(shape)

        return x * cos + self._rotate_half(x) * sin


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
        *,
        position_ids: torch.Tensor | None = None,
        position_offset: int = 0,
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

        query = self.rope(query, position_ids=position_ids, position_offset=position_offset)
        key = self.rope(key, position_ids=position_ids, position_offset=position_offset)
        return query, key, value

    def forward_with_cache(
        self,
        x: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        position_ids: torch.Tensor | None = None,
        position_offset: int = 0,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run inference attention with explicit KV cache, leaving training forward untouched."""
        batch_size = x.size(0)
        query, key, value = self.project_qkv(
            x, position_ids=position_ids, position_offset=position_offset
        )
        if past_kv is not None:
            past_key, past_value = past_kv
            key = torch.cat((past_key, key), dim=-2)
            value = torch.cat((past_value, value), dim=-2)

        if attention_mask is not None:
            y = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                enable_gqa=self.num_kv_heads != self.num_heads,
            )
        else:
            y = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=past_kv is None and query.size(-2) > 1,
                enable_gqa=self.num_kv_heads != self.num_heads,
            )
        y = y.transpose(1, 2).reshape(batch_size, -1, self.embed_dimension)
        return self.c_proj(y), (key, value)

    def forward(self, x):
        batch_size = x.size(0)
        query, key, value = self.project_qkv(x)

        if self.training:
            dropout = self.dropout
        else:
            dropout = 0.0

        y = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=None,
            dropout_p=dropout,
            is_causal=True,
            enable_gqa=self.num_kv_heads != self.num_heads,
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

    def attn_residual(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn_norm(x)
        x = self.attn(x)
        x = self.post_attn_norm(x)
        return self.attn_dropout(x)

    def ffn_residual(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = self.post_ffn_norm(x)
        return self.ffn_dropout(x)

    def forward(self, x):
        x = x + self.attn_residual(x)
        return x + self.ffn_residual(x)

    def forward_with_cache(
        self,
        x: torch.Tensor,
        *,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        position_ids: torch.Tensor | None = None,
        position_offset: int = 0,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run one block during cached autoregressive decoding."""
        attn_out, next_kv = self.attn.forward_with_cache(
            self.attn_norm(x),
            past_kv=past_kv,
            position_ids=position_ids,
            position_offset=position_offset,
            attention_mask=attention_mask,
        )
        x = x + self.attn_dropout(self.post_attn_norm(attn_out))
        return x + self.ffn_residual(x), next_kv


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

    def forward_hidden(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(x)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)

    def forward(self, x: torch.Tensor, *, return_hidden: bool = False) -> torch.Tensor:
        hidden = self.forward_hidden(x)
        if return_hidden:
            return hidden
        return F.linear(hidden, self.embeddings.weight, bias=None)

    def forward_with_cache(
        self,
        x: torch.Tensor,
        *,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        position_ids: torch.Tensor | None = None,
        position_offset: int = 0,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run inference forward pass returning logits and updated per-layer KV cache."""
        hidden = self.embeddings(x)
        next_key_values: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            past_kv = past_key_values[idx] if past_key_values is not None else None
            hidden, layer_kv = layer.forward_with_cache(
                hidden,
                past_kv=past_kv,
                position_ids=position_ids,
                position_offset=position_offset,
                attention_mask=attention_mask,
            )
            next_key_values.append(layer_kv)
        hidden = self.norm(hidden)
        return F.linear(hidden, self.embeddings.weight, bias=None), next_key_values
