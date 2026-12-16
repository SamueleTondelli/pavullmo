"""KV-cached, torch.compile-accelerated streaming inference engine for PavuLLMo."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any

from loguru import logger
import sentencepiece as spm
import torch

from model import DecoderTransformer, StaticKVCache
from pavullmo.chat import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    resolve_model_and_checkpoint,
    sample_next_token,
    trim_history_to_fit,
    validate_chat_tokenizer,
)
from pavullmo.generate import load_model


@dataclass(slots=True)
class StreamChunk:
    """One incremental text chunk or final completion telemetry event."""

    delta: str
    done: bool
    finish_reason: str | None
    prompt_tokens: int
    generated_tokens: int
    ttft_s: float
    elapsed_s: float
    tokens_per_sec: float
    trimmed_history: list[dict[str, str]]
    dropped_turns: int


class ChatEngine:
    """Thread-safe single-stream KV-cached chat engine preserving exact model dtypes."""

    def __init__(
        self,
        model: DecoderTransformer,
        tokenizer: spm.SentencePieceProcessor,
        device: torch.device,
        *,
        model_name: str = "pavullmo",
        checkpoint_path: Path | None = None,
        compile_decode: bool = True,
        compile_mode: str = "reduce-overhead",
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.model_name = model_name
        self.checkpoint_path = checkpoint_path
        self.vocab_size = model.config.vocab_size
        self.sequence_length = model.config.seq_len
        self.special_ids = validate_chat_tokenizer(tokenizer, self.vocab_size)
        self._use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.kv_cache = StaticKVCache.for_model(model, batch_size=1, device=device)

        self._token_buf = torch.zeros((1, 1), dtype=torch.long, device=device)
        self._pos_buf = torch.zeros((1,), dtype=torch.long, device=device)
        # Strict invariant: contains exactly the tokens already written into kv_cache.
        self._cached_token_ids: list[int] = []
        self._lock = threading.Lock()

        self.compile_mode = compile_mode
        self.compiled = False
        self._decode_fn = self._decode_step
        if compile_decode and device.type == "cuda":
            try:
                compiled_fn = torch.compile(self._decode_step, mode=compile_mode)
                self._decode_fn = compiled_fn
                self.compiled = True
                self._warmup_decode()
            except Exception as error:  # pragma: no cover - hardware/compiler dependent
                logger.warning(
                    "Falling back to eager KV-cached decoding (torch.compile failed: {})",
                    error,
                )
                self._decode_fn = self._decode_step
                self.compiled = False
                self.reset_cache()

    @classmethod
    def from_paths(
        cls,
        model_path: Path,
        tokenizer_path: Path,
        *,
        checkpoint: Path | None = None,
        device: torch.device,
        compile_decode: bool = True,
        compile_mode: str = "reduce-overhead",
    ) -> ChatEngine:
        """Load model weights and SentencePiece tokenizer from disk."""
        model_dir, checkpoint_path = resolve_model_and_checkpoint(model_path, checkpoint)
        resolved_tok = tokenizer_path.expanduser().resolve()
        if not resolved_tok.is_file():
            raise FileNotFoundError(f"tokenizer not found: {resolved_tok}")
        tokenizer = spm.SentencePieceProcessor(model_file=str(resolved_tok))
        model, _, _ = load_model(model_dir, device, checkpoint=checkpoint_path)
        return cls(
            model,
            tokenizer,
            device,
            model_name=model_dir.name,
            checkpoint_path=checkpoint_path or model_dir,
            compile_decode=compile_decode,
            compile_mode=compile_mode,
        )

    def _autocast_context(self):
        if self._use_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _decode_step(
        self, token_id: torch.Tensor, cache_pos: torch.Tensor
    ) -> torch.Tensor:
        return self.model(token_id, kv_cache=self.kv_cache, cache_pos=cache_pos)[0, -1]

    def _run_decode_step(self, token_id: int, pos: int) -> torch.Tensor:
        self._token_buf.fill_(token_id)
        self._pos_buf.fill_(pos)
        if self.compiled:
            torch.compiler.cudagraph_mark_step_begin()
        logits = self._decode_fn(self._token_buf, self._pos_buf)
        # Clone so the next CUDA graph replay does not overwrite the returned slice.
        return logits.clone() if self.compiled else logits

    @torch.inference_mode()
    def _warmup_decode(self) -> None:
        if self.sequence_length < 4:
            self.reset_cache()
            return
        bos_id = self.special_ids["bos"]
        with self._autocast_context():
            prefill = torch.tensor([[bos_id, bos_id]], dtype=torch.long, device=self.device)
            prefill_pos = torch.tensor([0, 1], dtype=torch.long, device=self.device)
            self.model(
                prefill,
                kv_cache=self.kv_cache,
                cache_pos=prefill_pos,
                last_token_only=True,
            )
            self._run_decode_step(bos_id, 2)
            self._run_decode_step(bos_id, 3)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.reset_cache()

    def reset_cache(self) -> None:
        """Clear KV cache buffers and tracked prefix tokens."""
        self.kv_cache.reset()
        self._cached_token_ids.clear()

    def info(self) -> dict[str, Any]:
        """Return model, dtype, device, and engine metadata for UI display."""
        cfg = self.model.config
        total_params = sum(p.numel() for p in self.model.parameters())
        if self.device.type == "cuda":
            device_name = torch.cuda.get_device_name(self.device)
            dtype_label = "fp32 weights + bf16 autocast" if self._use_bf16 else "fp32"
        else:
            device_name = "CPU"
            dtype_label = str(self.model.embeddings.weight.dtype).replace("torch.", "")
        return {
            "model_name": self.model_name,
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else "",
            "params": total_params,
            "seq_len": cfg.seq_len,
            "n_blocks": cfg.n_blocks,
            "embed_dim": cfg.embed_dim,
            "attn_heads": cfg.attn_heads,
            "num_kv_heads": cfg.num_kv_heads or cfg.attn_heads,
            "peri_ln": cfg.peri_ln,
            "qk_norm": cfg.qk_norm,
            "rope_scaling": cfg.rope_scaling.kind,
            "device": str(self.device),
            "device_name": device_name,
            "dtype": dtype_label,
            "kv_cache_dtype": str(self.kv_cache.dtype).replace("torch.", ""),
            "compiled": self.compiled,
            "compile_mode": self.compile_mode if self.compiled else "eager",
            "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
        }

    def _compute_prefix_overlap(self, prompt_ids: list[int]) -> int:
        # Cap at len(prompt_ids) - 1 so at least one token runs to emit logits.
        max_prefix = min(len(self._cached_token_ids), len(prompt_ids) - 1)
        lcp = 0
        while lcp < max_prefix and self._cached_token_ids[lcp] == prompt_ids[lcp]:
            lcp += 1
        return lcp

    @torch.inference_mode()
    def stream_reply(
        self,
        history: Sequence[dict[str, str]],
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k: int = DEFAULT_TOP_K,
        top_p: float = DEFAULT_TOP_P,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        generator: torch.Generator | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream decoded UTF-8 text deltas and final telemetry for one assistant turn."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")
        if top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty must be >= 1.0")

        with self._lock:
            trimmed_history, prompt_ids, dropped_turns = trim_history_to_fit(
                self.tokenizer,
                self.special_ids,
                history,
                self.sequence_length,
                system_prompt=system_prompt,
                min_response_tokens=1,
            )
            stop_ids = {self.special_ids["eos"], self.special_ids["user"]}
            blocked_ids = {
                tid
                for tid in (
                    self.special_ids["unk"],
                    self.special_ids["bos"],
                    self.special_ids["pad"],
                    self.special_ids["system"],
                    self.special_ids["assistant"],
                )
                if tid >= 0
            }

            step_budget = min(max_new_tokens, self.sequence_length - len(prompt_ids))
            generated_ids: list[int] = []
            emitted_text = ""
            finish_reason = "length"
            ttft_s = 0.0
            t_start = time.perf_counter()

            with self._autocast_context():
                lcp = self._compute_prefix_overlap(prompt_ids)
                new_tokens = prompt_ids[lcp:]
                if len(new_tokens) == 1:
                    logits = self._run_decode_step(new_tokens[0], lcp)
                else:
                    input_ids = torch.tensor(
                        new_tokens, dtype=torch.long, device=self.device
                    ).unsqueeze(0)
                    cache_pos = torch.arange(
                        lcp, len(prompt_ids), dtype=torch.long, device=self.device
                    )
                    logits = self.model(
                        input_ids,
                        kv_cache=self.kv_cache,
                        cache_pos=cache_pos,
                        last_token_only=True,
                    )[0, -1]
                self._cached_token_ids = list(prompt_ids)

                for step_idx in range(step_budget):
                    if cancel_event is not None and cancel_event.is_set():
                        finish_reason = "cancelled"
                        break

                    next_token = sample_next_token(
                        logits,
                        blocked_ids=blocked_ids,
                        generated_ids=generated_ids,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        generator=generator,
                    )
                    if next_token in stop_ids:
                        finish_reason = "stop"
                        break

                    generated_ids.append(next_token)
                    now = time.perf_counter()
                    if len(generated_ids) == 1:
                        ttft_s = now - t_start

                    decoded = self.tokenizer.decode(generated_ids)
                    if not emitted_text:
                        decoded = decoded.lstrip()

                    is_last_step = step_idx + 1 >= step_budget
                    # Wait for complete UTF-8 byte-fallback sequences before emitting.
                    if (
                        not decoded.endswith("\ufffd") or is_last_step
                    ) and len(decoded) > len(emitted_text):
                        delta = decoded[len(emitted_text) :]
                        emitted_text = decoded
                        elapsed_s = max(now - t_start, 1e-6)
                        yield StreamChunk(
                            delta=delta,
                            done=False,
                            finish_reason=None,
                            prompt_tokens=len(prompt_ids),
                            generated_tokens=len(generated_ids),
                            ttft_s=ttft_s,
                            elapsed_s=elapsed_s,
                            tokens_per_sec=len(generated_ids) / elapsed_s,
                            trimmed_history=trimmed_history,
                            dropped_turns=dropped_turns,
                        )

                    if cancel_event is not None and cancel_event.is_set():
                        finish_reason = "cancelled"
                        break

                    if not is_last_step:
                        pos = len(prompt_ids) + len(generated_ids) - 1
                        logits = self._run_decode_step(next_token, pos)
                        self._cached_token_ids.append(next_token)

            elapsed_s = max(time.perf_counter() - t_start, 1e-6)
            if not generated_ids and ttft_s == 0.0:
                ttft_s = elapsed_s
            final_decoded = self.tokenizer.decode(generated_ids).strip()
            trailing_delta = (
                final_decoded[len(emitted_text) :]
                if len(final_decoded) > len(emitted_text)
                else ""
            )
            yield StreamChunk(
                delta=trailing_delta,
                done=True,
                finish_reason=finish_reason,
                prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated_ids),
                ttft_s=ttft_s,
                elapsed_s=elapsed_s,
                tokens_per_sec=len(generated_ids) / elapsed_s,
                trimmed_history=trimmed_history,
                dropped_turns=dropped_turns,
            )

    def generate_reply(
        self,
        history: Sequence[dict[str, str]],
        *,
        system_prompt: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k: int = DEFAULT_TOP_K,
        top_p: float = DEFAULT_TOP_P,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        generator: torch.Generator | None = None,
    ) -> tuple[str, list[dict[str, str]], int]:
        """Collect a full assistant reply synchronously using the KV-cached engine."""
        parts: list[str] = []
        last_chunk: StreamChunk | None = None
        for chunk in self.stream_reply(
            history,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            generator=generator,
        ):
            if chunk.delta:
                parts.append(chunk.delta)
            last_chunk = chunk
        assert last_chunk is not None
        return "".join(parts).strip(), last_chunk.trimmed_history, last_chunk.dropped_turns
