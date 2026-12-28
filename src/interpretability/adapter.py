"""Non-invasive TransformerLens-style hook adapter for DecoderTransformer."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
import re
from typing import Any

import sentencepiece as spm
import torch
import torch.nn as nn
from tqdm import tqdm

from model import DecoderTransformer
from pavullmo.chat import (
    DEFAULT_SYSTEM_PROMPT,
    build_chat_prompt_ids,
    resolve_model_and_checkpoint,
    validate_chat_tokenizer,
)
from pavullmo.generate import load_model

DEFAULT_SFT_USER_TEMPLATE = (
    "La seguente affermazione è vera? Rispondi solo con Sì o No.\n{statement}"
)

_GLOBAL_HOOK_ALIASES: dict[str, str] = {
    "embed": "hook_embed",
    "hook_embed": "hook_embed",
    "ln_final": "hook_ln_final",
    "hook_ln_final": "hook_ln_final",
}

_LAYER_HOOK_POINTS: tuple[str, ...] = (
    "resid_pre",
    "resid_mid",
    "resid_post",
    "attn_out",
    "mlp_out",
)

_LAYER_HOOK_ALIASES: dict[str, str] = {
    **{name: f"hook_{name}" for name in _LAYER_HOOK_POINTS},
    **{f"hook_{name}": f"hook_{name}" for name in _LAYER_HOOK_POINTS},
}

_CANONICAL_LAYER_RE = re.compile(r"^blocks\.(\d+)\.(hook_(?:resid_pre|resid_mid|resid_post|attn_out|mlp_out))$")

HookFn = Callable[[torch.Tensor, str], torch.Tensor | None]


class _StopForward(Exception):
    """Internal control-flow signal for early stopping inside run_with_cache/run_with_hooks."""


def get_act_name(name: str, layer: int | None = None) -> str:
    """Map TransformerLens-style short names to canonical hook names.

    Examples:
        get_act_name("embed") -> "hook_embed"
        get_act_name("ln_final") -> "hook_ln_final"
        get_act_name("resid_post", 14) -> "blocks.14.hook_resid_post"
        get_act_name("blocks.14.hook_resid_post") -> "blocks.14.hook_resid_post"
    """
    if layer is None:
        if name in _GLOBAL_HOOK_ALIASES:
            return _GLOBAL_HOOK_ALIASES[name]
        if _CANONICAL_LAYER_RE.fullmatch(name):
            return name
        raise ValueError(
            f"unknown activation name {name!r}; expected one of "
            f"{sorted(_GLOBAL_HOOK_ALIASES)}, a layer hook with layer=..., "
            f"or a canonical 'blocks.<L>.hook_<point>' name"
        )

    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ValueError(f"layer must be a non-negative integer, got {layer!r}")
    hook_suffix = _LAYER_HOOK_ALIASES.get(name)
    if hook_suffix is None:
        raise ValueError(
            f"unknown layer hook point {name!r}; expected one of {list(_LAYER_HOOK_POINTS)}"
        )
    return f"blocks.{layer}.{hook_suffix}"


class ActivationCache(Mapping[str, torch.Tensor]):
    """Read-only dict wrapper supporting cache['blocks.L.hook_resid_post'] and cache['resid_post', L]."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self._tensors = tensors

    @staticmethod
    def _resolve_key(key: str | tuple[str, int]) -> str:
        if isinstance(key, tuple):
            if len(key) != 2:
                raise KeyError(f"tuple cache key must be (name, layer), got {key!r}")
            return get_act_name(key[0], key[1])
        return get_act_name(key) if key in _GLOBAL_HOOK_ALIASES or _CANONICAL_LAYER_RE.fullmatch(key) else key

    def __getitem__(self, key: str | tuple[str, int]) -> torch.Tensor:
        return self._tensors[self._resolve_key(key)]

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            return self._resolve_key(key) in self._tensors
        if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str) and isinstance(key[1], int):
            try:
                return get_act_name(key[0], key[1]) in self._tensors
            except ValueError:
                return False
        return False

    def __iter__(self) -> Iterator[str]:
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    def __repr__(self) -> str:
        return f"ActivationCache({list(self._tensors.keys())!r})"


class BatchTokenizer:
    """Right-padding batch wrapper around SentencePieceProcessor."""

    def __init__(self, processor: spm.SentencePieceProcessor) -> None:
        self.processor = processor
        self.vocab_size = int(processor.vocab_size())
        self.bos_id = int(processor.bos_id())
        if self.bos_id < 0:
            raise ValueError("tokenizer must define a BOS token")
        self.eos_id = int(processor.eos_id())
        pad_id = int(processor.pad_id())
        if pad_id >= 0:
            self.pad_id = pad_id
        elif self.eos_id >= 0:
            self.pad_id = self.eos_id
        else:
            raise ValueError("tokenizer must define either a PAD token or an EOS token")

    @classmethod
    def from_file(cls, path: Path | str) -> BatchTokenizer:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"tokenizer not found: {resolved}")
        return cls(spm.SentencePieceProcessor(model_file=str(resolved)))

    def pad_token_id_batch(
        self,
        id_lists: Sequence[Sequence[int]],
        *,
        max_length: int,
        truncate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Right-pad pre-encoded token ID lists into (input_ids, attention_mask)."""
        if not id_lists:
            raise ValueError("id_lists must be non-empty")
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")

        encoded: list[list[int]] = []
        for raw_ids in id_lists:
            ids = list(raw_ids)
            if not ids:
                raise ValueError("encoded sequence is empty; enable add_bos or pass non-empty text")
            if len(ids) > max_length:
                if not truncate:
                    raise ValueError(
                        f"sequence length {len(ids)} exceeds max_length={max_length}"
                    )
                ids = ids[:max_length]
            encoded.append(ids)

        batch_max = max(len(ids) for ids in encoded)
        input_ids = torch.full(
            (len(encoded), batch_max),
            fill_value=self.pad_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((len(encoded), batch_max), dtype=torch.long)
        for row, ids in enumerate(encoded):
            length = len(ids)
            input_ids[row, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, :length] = 1
        return input_ids, attention_mask

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        max_length: int,
        add_bos: bool = True,
        truncate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode texts into right-padded (input_ids, attention_mask) tensors.

        Returns:
            input_ids: int64 tensor of shape [batch, seq_len]
            attention_mask: int64 tensor of shape [batch, seq_len] (1=real, 0=pad)
        """
        if not texts:
            raise ValueError("texts must be non-empty")
        encoded: list[list[int]] = []
        for text in texts:
            ids = list(self.processor.encode(text, out_type=int))
            if add_bos:
                ids = [self.bos_id, *ids]
            encoded.append(ids)
        return self.pad_token_id_batch(encoded, max_length=max_length, truncate=truncate)

    def encode_sft_batch(
        self,
        texts: Sequence[str],
        *,
        max_length: int,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        user_template: str = DEFAULT_SFT_USER_TEMPLATE,
        truncate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Format statements with the PavuLLMo SFT chat template and right-pad."""
        if not texts:
            raise ValueError("texts must be non-empty")
        special_ids = validate_chat_tokenizer(self.processor, self.vocab_size)
        encoded = [
            build_chat_prompt_ids(
                self.processor,
                special_ids,
                [{"role": "user", "content": user_template.format(statement=text)}],
                system_prompt=system_prompt,
            )
            for text in texts
        ]
        return self.pad_token_id_batch(encoded, max_length=max_length, truncate=truncate)


class ProbingModel:
    """Thin TransformerLens-style probing adapter over an unmodified DecoderTransformer."""

    def __init__(
        self,
        model: DecoderTransformer,
        tokenizer: BatchTokenizer,
        device: torch.device,
    ) -> None:
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError(
                f"tokenizer vocabulary size {tokenizer.vocab_size} does not match "
                f"model vocabulary size {model.config.vocab_size}"
            )
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_paths(
        cls,
        model_path: Path | str,
        tokenizer_path: Path | str,
        *,
        checkpoint: Path | str | None = None,
        device: torch.device | None = None,
    ) -> ProbingModel:
        """Load an existing PavuLLMo run directory or checkpoint without modifying it."""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_arg = Path(checkpoint) if checkpoint is not None else None
        model_path_obj = Path(model_path).expanduser()
        if model_path_obj.is_file():
            model_path_obj = model_path_obj.resolve()
        model_dir, resolved_ckpt = resolve_model_and_checkpoint(model_path_obj, ckpt_arg)
        model, _, _ = load_model(model_dir, device, checkpoint=resolved_ckpt)
        tokenizer = BatchTokenizer.from_file(tokenizer_path)
        return cls(model, tokenizer, device)

    @property
    def num_layers(self) -> int:
        return int(self.model.config.n_blocks)

    @property
    def d_model(self) -> int:
        return int(self.model.config.embed_dim)

    @property
    def seq_len(self) -> int:
        return int(self.model.config.seq_len)

    def _autocast_context(self, *, use_bf16: bool):
        if use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _validate_stop_at_layer(self, stop_at_layer: int | None) -> None:
        if stop_at_layer is None:
            return
        if (
            isinstance(stop_at_layer, bool)
            or not isinstance(stop_at_layer, int)
            or not (1 <= stop_at_layer <= self.num_layers)
        ):
            raise ValueError(
                f"stop_at_layer must be in 1..{self.num_layers}, got {stop_at_layer!r}"
            )

    def _all_hook_names(self, *, stop_at_layer: int | None = None) -> list[str]:
        layer_limit = self.num_layers if stop_at_layer is None else stop_at_layer
        names = ["hook_embed"]
        for layer_idx in range(layer_limit):
            for point in _LAYER_HOOK_POINTS:
                names.append(f"blocks.{layer_idx}.hook_{point}")
        if stop_at_layer is None or stop_at_layer == self.num_layers:
            names.append("hook_ln_final")
        return names

    def _resolve_hook_target(self, canonical_name: str) -> tuple[nn.Module, str]:
        if canonical_name == "hook_embed":
            return self.model.embeddings, "post"
        if canonical_name == "hook_ln_final":
            return self.model.norm, "post"
        match = _CANONICAL_LAYER_RE.fullmatch(canonical_name)
        if match is None:
            raise ValueError(f"unknown hook name {canonical_name!r}")
        layer_idx = int(match.group(1))
        hook_suffix = match.group(2)
        if not (0 <= layer_idx < self.num_layers):
            raise ValueError(
                f"layer index {layer_idx} out of range for model with {self.num_layers} layers"
            )
        block = self.model.layers[layer_idx]
        if hook_suffix == "hook_resid_pre":
            return block, "pre"
        if hook_suffix == "hook_resid_mid":
            # Exact residual stream after attention addition and before FFN pre-norm
            # for both standard Pre-LN and Peri-LN blocks.
            return block.ffn_norm, "pre"
        if hook_suffix == "hook_resid_post":
            return block, "post"
        if hook_suffix == "hook_attn_out":
            return block.attn_dropout, "post"
        if hook_suffix == "hook_mlp_out":
            return block.ffn_dropout, "post"
        raise ValueError(f"unsupported hook suffix {hook_suffix!r}")

    def _resolve_names_filter(
        self,
        names_filter: Sequence[str] | Callable[[str], bool] | None,
        *,
        stop_at_layer: int | None,
    ) -> list[str]:
        layer_limit = self.num_layers if stop_at_layer is None else stop_at_layer
        if names_filter is None:
            return [f"blocks.{layer_idx}.hook_resid_post" for layer_idx in range(layer_limit)]
        if callable(names_filter):
            return [
                name
                for name in self._all_hook_names(stop_at_layer=stop_at_layer)
                if names_filter(name)
            ]
        resolved: list[str] = []
        seen: set[str] = set()
        for raw_name in names_filter:
            canonical = get_act_name(raw_name)
            # Validate target existence and layer bounds eagerly.
            self._resolve_hook_target(canonical)
            if canonical not in seen:
                seen.add(canonical)
                resolved.append(canonical)
        return resolved

    def _make_stop_hook(self, handles: list[Any], stop_at_layer: int) -> None:
        if stop_at_layer >= self.num_layers:
            return

        def _stop(_mod: nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
            raise _StopForward()

        handles.append(self.model.layers[stop_at_layer - 1].register_forward_hook(_stop))

    def run_with_cache(
        self,
        input_ids: torch.Tensor,
        *,
        names_filter: Sequence[str] | Callable[[str], bool] | None = None,
        stop_at_layer: int | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        use_bf16: bool = True,
    ) -> tuple[torch.Tensor | None, ActivationCache]:
        """Run forward pass and cache requested activations with optional early stopping."""
        self._validate_stop_at_layer(stop_at_layer)
        selected_names = self._resolve_names_filter(names_filter, stop_at_layer=stop_at_layer)

        captured: dict[str, torch.Tensor] = {}
        handles: list[Any] = []
        for canonical in selected_names:
            module, kind = self._resolve_hook_target(canonical)
            if kind == "pre":
                def _pre_hook(
                    _mod: nn.Module,
                    args: tuple[Any, ...],
                    key: str = canonical,
                ) -> None:
                    if args:
                        captured[key] = args[0].detach()

                handles.append(module.register_forward_pre_hook(_pre_hook))
            else:
                def _post_hook(
                    _mod: nn.Module,
                    _args: tuple[Any, ...],
                    output: torch.Tensor,
                    key: str = canonical,
                ) -> None:
                    captured[key] = output.detach()

                handles.append(module.register_forward_hook(_post_hook))

        if stop_at_layer is not None:
            self._make_stop_hook(handles, stop_at_layer)

        logits: torch.Tensor | None = None
        try:
            with torch.inference_mode(), self._autocast_context(use_bf16=use_bf16):
                logits = self.model(
                    input_ids.to(self.device),
                    position_ids=position_ids.to(self.device) if position_ids is not None else None,
                    attn_mask=attn_mask.to(self.device) if attn_mask is not None else None,
                )
        except _StopForward:
            logits = None
        finally:
            for handle in handles:
                handle.remove()

        return logits, ActivationCache(captured)

    def run_with_hooks(
        self,
        input_ids: torch.Tensor,
        *,
        fwd_hooks: Sequence[tuple[str, HookFn]] = (),
        stop_at_layer: int | None = None,
        position_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        use_bf16: bool = True,
    ) -> torch.Tensor | None:
        """Run forward pass with temporary TransformerLens-style hooks (for interventions)."""
        self._validate_stop_at_layer(stop_at_layer)
        handles: list[Any] = []
        for raw_name, hook_fn in fwd_hooks:
            canonical = get_act_name(raw_name)
            module, kind = self._resolve_hook_target(canonical)
            if kind == "pre":
                def _pre_hook(
                    _mod: nn.Module,
                    args: tuple[Any, ...],
                    fn: HookFn = hook_fn,
                    key: str = canonical,
                ) -> tuple[Any, ...] | None:
                    if not args:
                        return None
                    updated = fn(args[0], key)
                    if updated is None:
                        return None
                    return (updated, *args[1:])

                handles.append(module.register_forward_pre_hook(_pre_hook))
            else:
                def _post_hook(
                    _mod: nn.Module,
                    _args: tuple[Any, ...],
                    output: torch.Tensor,
                    fn: HookFn = hook_fn,
                    key: str = canonical,
                ) -> torch.Tensor | None:
                    return fn(output, key)

                handles.append(module.register_forward_hook(_post_hook))

        if stop_at_layer is not None:
            self._make_stop_hook(handles, stop_at_layer)

        logits: torch.Tensor | None = None
        try:
            with torch.inference_mode(), self._autocast_context(use_bf16=use_bf16):
                logits = self.model(
                    input_ids.to(self.device),
                    position_ids=position_ids.to(self.device) if position_ids is not None else None,
                    attn_mask=attn_mask.to(self.device) if attn_mask is not None else None,
                )
        except _StopForward:
            logits = None
        finally:
            for handle in handles:
                handle.remove()

        return logits

    def extract_activations(
        self,
        statements: Sequence[str],
        layers: Sequence[int],
        *,
        batch_size: int = 32,
        hook_point: str = "resid_post",
        max_length: int | None = None,
        add_bos: bool = True,
        require_period: bool = False,
        sft: bool = False,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        user_template: str = DEFAULT_SFT_USER_TEMPLATE,
        show_progress: bool = False,
        use_bf16: bool = True,
    ) -> dict[int, torch.Tensor]:
        """Extract last-real-token activations for statements as float32 CPU tensors.

        Right-padding with causal attention ensures real tokens never attend to trailing
        pad tokens, so attn_mask=None keeps native causal SDPA exact and fast.
        """
        if not statements:
            raise ValueError("statements must be non-empty")
        if not layers:
            raise ValueError("layers must be non-empty")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        unique_layers = list(dict.fromkeys(layers))
        for layer in unique_layers:
            if isinstance(layer, bool) or not isinstance(layer, int) or not (0 <= layer < self.num_layers):
                raise ValueError(
                    f"layer index {layer!r} out of range for model with {self.num_layers} layers"
                )
        if require_period:
            for stmt in statements:
                if not stmt.rstrip().endswith("."):
                    raise ValueError(f"statement does not end with a period: {stmt!r}")

        limit = self.seq_len if max_length is None else min(max_length, self.seq_len)
        hook_names = [get_act_name(hook_point, layer) for layer in unique_layers]
        stop_at_layer = max(unique_layers) + 1
        collected: dict[int, list[torch.Tensor]] = {layer: [] for layer in unique_layers}

        starts = range(0, len(statements), batch_size)
        iterator = tqdm(starts, desc="Extracting activations", leave=False) if show_progress else starts
        for start in iterator:
            batch = statements[start : start + batch_size]
            if sft:
                input_ids, attention_mask = self.tokenizer.encode_sft_batch(
                    batch,
                    max_length=limit,
                    system_prompt=system_prompt,
                    user_template=user_template,
                    truncate=True,
                )
            else:
                input_ids, attention_mask = self.tokenizer.encode_batch(
                    batch,
                    max_length=limit,
                    add_bos=add_bos,
                    truncate=True,
                )
            _, cache = self.run_with_cache(
                input_ids,
                names_filter=hook_names,
                stop_at_layer=stop_at_layer,
                use_bf16=use_bf16,
            )
            last_token_idx = attention_mask.sum(dim=1) - 1
            for layer, hook_name in zip(unique_layers, hook_names):
                hidden = cache[hook_name]
                row_idx = torch.arange(hidden.size(0), device=hidden.device)
                pos_idx = last_token_idx.to(hidden.device)
                acts = hidden[row_idx, pos_idx].detach().cpu().float()
                collected[layer].append(acts)

        return {layer: torch.cat(chunks, dim=0) for layer, chunks in collected.items()}
