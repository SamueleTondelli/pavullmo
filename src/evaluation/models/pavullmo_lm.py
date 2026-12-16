"""lm-evaluation-harness adapter for PavuLLMo DecoderTransformer checkpoints."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import re
from typing import Any

import sentencepiece as spm
import torch
import torch.nn.functional as F
from loguru import logger
from tqdm import tqdm

from pavullmo.generate import load_model

DEFAULT_CHAT_SYSTEM_PROMPT = (
    "Sei un assistente AI competente in italiano. Rispondi in modo accurato, "
    "utile e verificabile. Se mancano dati, dichiara l'incertezza invece di "
    "inventare. Segui esattamente la richiesta dell'utente, incluse eventuali "
    "indicazioni su lunghezza e formato. Evita boilerplate generici finali come "
    '"spero che questo ti sia utile", "non esitare a fare altre domande", "fammi '
    'sapere". Fornisci output strutturati (JSON, CSV, YAML) senza alcun commento '
    "aggiuntivo, se richiesti.\n\nSe il testo ti ordina di tradurre verso "
    "l'italiano, il tuo output finale deve assolutamente essere in lingua italiana."
)

_CHAT_ROLE_TOKENS = ("<system>", "<user>", "<assistant>")
_CHAT_ROLE_RE = re.compile(r"(<system>|<user>|<assistant>)")


def _require_lm_eval():
    try:
        import lm_eval
        from lm_eval import utils as lm_utils
        from lm_eval.api.instance import Instance
        from lm_eval.api.model import TemplateLM
        from lm_eval.api.registry import register_model
        from lm_eval.models.utils import Collator
    except ImportError as error:
        raise ImportError(
            "lm-evaluation-harness is required for benchmark evaluation; "
            "install it with `uv sync --extra eval`."
        ) from error
    return lm_eval, lm_utils, Instance, TemplateLM, register_model, Collator


def encode_with_chat_roles(
    tokenizer: spm.SentencePieceProcessor,
    text: str,
    *,
    add_bos: bool = True,
) -> list[int]:
    """Tokenize text while emitting exact piece IDs for PavuLLMo chat role tags.

    Matches `chat.py`'s `format_chat_prompt_ids` by encoding each role tag
    directly with `piece_to_id` rather than letting SentencePiece prepend `▁` to
    `<system>`, `<user>`, or `<assistant>`. Plain prompts without role tags
    follow standard SentencePiece encoding unchanged.
    """
    bos_id = tokenizer.bos_id()
    if not _CHAT_ROLE_RE.search(text):
        ids = tokenizer.encode(text, out_type=int)
        if not add_bos:
            return ids
        if ids and ids[0] == bos_id:
            return ids
        return [bos_id, *ids]

    unk_id = tokenizer.unk_id()
    ids: list[int] = [bos_id] if add_bos else []
    for part in _CHAT_ROLE_RE.split(text):
        if not part:
            continue
        if part in _CHAT_ROLE_TOKENS:
            role_id = tokenizer.piece_to_id(part)
            if role_id == unk_id:
                raise ValueError(f"tokenizer does not define {part}")
            ids.append(role_id)
        else:
            ids.extend(tokenizer.encode(part, out_type=int))
    return ids


def encode_pair(
    tokenizer: spm.SentencePieceProcessor,
    context: str,
    continuation: str,
    *,
    add_bos: bool = True,
) -> tuple[list[int], list[int]]:
    """Tokenize (context, continuation) cleanly for SentencePiece causal LMs.

    Moves trailing whitespace from ``context`` onto ``continuation`` so
    SentencePiece's leading-space metasymbol (``▁``) attaches to the continuation,
    matching full-sequence tokenization whenever possible.
    """
    if _CHAT_ROLE_RE.search(context):
        ctx_ids = encode_with_chat_roles(tokenizer, context, add_bos=add_bos)
        whole_ids = encode_with_chat_roles(
            tokenizer, context + continuation, add_bos=add_bos
        )
        if len(whole_ids) > len(ctx_ids) and whole_ids[: len(ctx_ids)] == ctx_ids:
            return ctx_ids, whole_ids[len(ctx_ids) :]
        cont_ids = tokenizer.encode(continuation, out_type=int)
        if not cont_ids:
            cont_ids = [tokenizer.eos_id()]
        return ctx_ids, cont_ids

    bos_prefix = [tokenizer.bos_id()] if add_bos else []
    if not context:
        cont_ids = tokenizer.encode(continuation, out_type=int)
        if not cont_ids:
            cont_ids = [tokenizer.eos_id()]
        return list(bos_prefix), cont_ids

    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]

    if not context:
        cont_ids = tokenizer.encode(continuation, out_type=int)
        if not cont_ids:
            cont_ids = [tokenizer.eos_id()]
        return list(bos_prefix), cont_ids

    ctx_ids = [*bos_prefix, *tokenizer.encode(context, out_type=int)]
    whole_ids = [*bos_prefix, *tokenizer.encode(context + continuation, out_type=int)]

    if len(whole_ids) > len(ctx_ids) and whole_ids[: len(ctx_ids)] == ctx_ids:
        return ctx_ids, whole_ids[len(ctx_ids) :]

    # Fallback if SentencePiece merges across the boundary or produces an empty suffix.
    cont_ids = tokenizer.encode(continuation, out_type=int)
    if not cont_ids:
        cont_ids = [tokenizer.eos_id()]
    return ctx_ids, cont_ids


def format_chat_prompt(
    chat_history: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Format OpenAI-style messages into PavuLLMo's `chat.py` prompt layout."""
    parts: list[str] = []
    for message in chat_history:
        role = message.get("role", "user")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported chat role {role!r}")
        content = (message.get("content", "") or "").strip()
        if role == "system" and not content:
            continue
        parts.append(f"<{role}>\n{content}\n")
    if add_generation_prompt:
        parts.append("<assistant>\n")
    return "".join(parts)


_, _lm_utils, _Instance, _TemplateLM, _register_model, _Collator = _require_lm_eval()


@_register_model("pavullmo")
class PavullmoLM(_TemplateLM):
    """EleutherAI lm-evaluation-harness backend for PavuLLMo checkpoints."""

    backend = "causal"

    def __init__(
        self,
        pretrained: str | Path,
        tokenizer: str | Path,
        checkpoint: str | Path | None = None,
        device: str = "auto",
        dtype: str = "bfloat16",
        batch_size: int | str = "auto",
        max_length: int = 0,
        max_gen_toks: int = 256,
        logits_cache: bool = True,
    ) -> None:
        super().__init__()
        if device == "auto":
            resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            resolved_device = torch.device(device)

        self._device = resolved_device
        self._dtype_name = dtype
        self.logits_cache = bool(logits_cache)
        self._max_gen_toks = int(max_gen_toks)

        if isinstance(batch_size, str):
            stripped = batch_size.strip()
            if stripped == "auto":
                self._batch_size = 16 if resolved_device.type == "cuda" else 4
                self._auto_batch = True
            else:
                self._batch_size = int(stripped)
                self._auto_batch = False
        else:
            self._batch_size = int(batch_size)
            self._auto_batch = False
        if self._batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")

        tokenizer_path = Path(tokenizer).expanduser().resolve()
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"tokenizer not found: {tokenizer_path}")
        self.sp_tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        self.tokenizer = self.sp_tokenizer
        self._tokenizer_path = tokenizer_path

        model_path = Path(pretrained).expanduser().resolve()
        if model_path.is_file():
            model_dir = model_path.parent
            ckpt_arg: Path | None = model_path
        else:
            model_dir = model_path
            ckpt_arg = Path(checkpoint) if checkpoint else None

        self.model, self._vocab_size, model_seq_len = load_model(
            model_dir, self._device, checkpoint=ckpt_arg
        )
        self._model_seq_len = int(model_seq_len)
        if self.sp_tokenizer.vocab_size() != self._vocab_size:
            raise ValueError(
                f"tokenizer vocabulary size {self.sp_tokenizer.vocab_size()} does not match "
                f"checkpoint vocabulary size {self._vocab_size}"
            )
        if self.sp_tokenizer.bos_id() < 0 or self.sp_tokenizer.eos_id() < 0:
            raise ValueError("tokenizer must define both BOS and EOS tokens")

        requested_max = int(max_length)
        self._max_length = (
            min(requested_max, self._model_seq_len)
            if requested_max > 0
            else self._model_seq_len
        )
        self._pad_id = (
            self.sp_tokenizer.pad_id()
            if self.sp_tokenizer.pad_id() >= 0
            else self.sp_tokenizer.eos_id()
        )
        logger.info(
            "Initialized PavullmoLM from {} (seq_len={}, max_length={}, device={}, batch_size={})",
            model_path,
            self._model_seq_len,
            self._max_length,
            self._device,
            self._batch_size,
        )

    @property
    def eot_token_id(self) -> int:
        return self.sp_tokenizer.eos_id()

    @property
    def prefix_token_id(self) -> int:
        return self.sp_tokenizer.bos_id()

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def tokenizer_name(self) -> str:
        return self._tokenizer_path.name

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        return format_chat_prompt(
            chat_history, add_generation_prompt=add_generation_prompt
        )

    def tok_encode(
        self, string: str, add_special_tokens: bool | None = None, **kwargs: Any
    ) -> list[int]:
        del kwargs
        return encode_with_chat_roles(
            self.sp_tokenizer,
            string,
            add_bos=add_special_tokens is not False,
        )

    def tok_decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            special = {
                tid
                for tid in (
                    self.sp_tokenizer.unk_id(),
                    self.sp_tokenizer.bos_id(),
                    self.sp_tokenizer.eos_id(),
                    self.sp_tokenizer.pad_id(),
                )
                if tid >= 0
            }
            tokens = [tid for tid in tokens if tid not in special]
        return self.sp_tokenizer.decode(tokens)

    def _encode_pair(
        self, context: str, continuation: str
    ) -> tuple[list[int], list[int]]:
        return encode_pair(self.sp_tokenizer, context, continuation, add_bos=True)

    def _autocast_context(self):
        if self._device.type != "cuda":
            return nullcontext()
        if self._dtype_name in ("bfloat16", "auto") and torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if self._dtype_name == "float16":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _score_chunk(
        self,
        chunk: list[tuple[tuple[str, str] | None, list[int], list[int]]],
        re_ord: Any = None,
    ) -> list[tuple[float, bool]]:
        inputs: list[torch.Tensor] = []
        scored_cont_lens: list[int] = []
        input_lengths: list[int] = []

        for _, context_enc, continuation_enc in chunk:
            if not context_enc:
                context_enc = [self.prefix_token_id]
            if not continuation_enc:
                raise ValueError("continuation_enc must be non-empty")

            combined = (context_enc + continuation_enc)[-(self.max_length + 1) :]
            inp = torch.tensor(combined[:-1], dtype=torch.long)
            inputs.append(inp)
            scored_cont_lens.append(min(len(continuation_enc), int(inp.numel())))
            input_lengths.append(int(inp.numel()))

        max_inp_len = max(input_lengths)
        batch_inp = torch.full(
            (len(inputs), max_inp_len),
            self._pad_id,
            dtype=torch.long,
            device=self._device,
        )
        for row_idx, inp in enumerate(inputs):
            batch_inp[row_idx, : inp.numel()] = inp.to(self._device)

        with torch.inference_mode(), self._autocast_context():
            logits = self.model(batch_inp)
            log_probs = F.log_softmax(logits.float(), dim=-1)

        results: list[tuple[float, bool]] = []
        for row_idx, (cache_key, ctx_toks, orig_cont_toks) in enumerate(chunk):
            cont_len = scored_cont_lens[row_idx]
            inplen = input_lengths[row_idx]
            slice_lp = log_probs[row_idx, inplen - cont_len : inplen, :].unsqueeze(0)
            greedy_tokens = slice_lp.argmax(dim=-1)

            if re_ord is not None:
                expanded = re_ord.get_cache(
                    req_str=cache_key,
                    cxt_toks=ctx_toks,
                    cont_toks=orig_cont_toks,
                    logits=slice_lp,
                )
            else:
                expanded = [(cache_key, orig_cont_toks, slice_lp)]

            for req_str, cached_cont, cached_lp in expanded:
                scored_cont = cached_cont[-cached_lp.size(1) :]
                target = torch.tensor(
                    scored_cont, dtype=torch.long, device=self._device
                ).unsqueeze(0)
                c_len = target.size(1)
                lp_tail = cached_lp[:, -c_len:, :]
                token_lps = lp_tail.gather(
                    dim=-1, index=target.unsqueeze(-1)
                ).squeeze(-1)
                total_lp = float(token_lps.sum().item())
                is_exact = bool(torch.equal(greedy_tokens[:, -c_len:], target))
                answer = (total_lp, is_exact)
                if req_str is not None:
                    self.cache_hook.add_partial("loglikelihood", req_str, answer)
                results.append(answer)
        return results

    def _run_chunk_with_oom_backoff(
        self,
        chunk: list[tuple[tuple[str, str] | None, list[int], list[int]]],
        re_ord: Any = None,
    ) -> list[tuple[float, bool]]:
        try:
            return self._score_chunk(chunk, re_ord=re_ord)
        except torch.OutOfMemoryError:
            if not self._auto_batch or len(chunk) <= 1 or self._device.type != "cuda":
                raise
            torch.cuda.empty_cache()
            mid = len(chunk) // 2
            logger.warning(
                "CUDA OOM on batch size {}; splitting into {} + {}",
                len(chunk),
                mid,
                len(chunk) - mid,
            )
            return (
                self._run_chunk_with_oom_backoff(chunk[:mid], re_ord=re_ord)
                + self._run_chunk_with_oom_backoff(chunk[mid:], re_ord=re_ord)
            )

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str] | None, list[int], list[int]]],
        disable_tqdm: bool = False,
        override_bs: int | None = None,
    ) -> list[tuple[float, bool]]:
        del disable_tqdm
        if not requests:
            return []

        def _collate(req: tuple[tuple[str, str] | None, list[int], list[int]]):
            toks = req[1] + req[2]
            return -len(toks), tuple(toks)

        def _lookup_one_token_cont(
            req: tuple[tuple[str, str] | None, list[int], list[int]],
        ):
            return req[1] + req[2][:-1]

        re_ord = _Collator(
            requests,
            sort_fn=_collate,
            group_by="contexts" if self.logits_cache else None,
            group_fn=_lookup_one_token_cont,
        )

        bs = override_bs if override_bs is not None else self._batch_size
        out: list[tuple[float, bool]] = []
        for chunk in re_ord.get_batched(n=bs):
            out.extend(self._run_chunk_with_oom_backoff(chunk, re_ord=re_ord))
        return re_ord.get_original(out)

    def loglikelihood_rolling(
        self, requests: list[_Instance], disable_tqdm: bool = False
    ) -> list[float]:
        all_windows: list[tuple[int, tuple[None, list[int], list[int]]]] = []
        window_counts: list[int] = []

        for req_idx, (string,) in enumerate(req.args for req in requests):
            token_list = self.tok_encode(string, add_special_tokens=False)
            rolling_windows = list(
                map(
                    _lm_utils.make_disjoint_window,
                    _lm_utils.get_rolling_token_windows(
                        token_list=token_list,
                        prefix_token=self.prefix_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )
            windows = [(None, ctx, cont) for ctx, cont in rolling_windows]
            all_windows.extend((req_idx, win) for win in windows)
            window_counts.append(len(windows))

        all_nlls: list[tuple[float, bool]] = []
        for start in range(0, len(all_windows), self._batch_size):
            batch = all_windows[start : start + self._batch_size]
            batch_windows = [win for _, win in batch]
            all_nlls.extend(
                self._loglikelihood_tokens(
                    batch_windows,
                    disable_tqdm=disable_tqdm,
                    override_bs=len(batch_windows),
                )
            )

        loglikelihoods: list[float] = []
        offset = 0
        for req_idx, count in enumerate(window_counts):
            total = sum(score for score, _ in all_nlls[offset : offset + count])
            loglikelihoods.append(total)
            offset += count
            (string,) = requests[req_idx].args
            self.cache_hook.add_partial("loglikelihood_rolling", (string,), total)
        return loglikelihoods

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        *,
        do_sample: bool,
        temperature: float,
        top_k: int,
    ) -> int:
        if not do_sample or temperature <= 0.0:
            return int(logits.argmax(dim=-1).item())
        scaled = logits.float() / temperature
        if top_k > 0:
            k = min(top_k, scaled.numel())
            cutoff = torch.topk(scaled, k).values[-1]
            scaled = scaled.masked_fill(scaled < cutoff, -torch.inf)
        probs = torch.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    def _generate_batch_with_cache(
        self,
        prompts: list[tuple[int, str, list[int]]],
        *,
        max_gen: int,
        do_sample: bool,
        temperature: float,
        top_k: int,
        stop_sequences: list[str],
        stop_token_ids: set[int],
    ) -> list[str]:
        batch_size = len(prompts)
        if batch_size == 0 or max_gen <= 0:
            return [""] * batch_size

        max_prompt_len = max(len(ids) for _, _, ids in prompts)
        input_ids = torch.full(
            (batch_size, max_prompt_len),
            self._pad_id,
            dtype=torch.long,
            device=self._device,
        )
        valid_mask = torch.zeros(
            (batch_size, max_prompt_len), dtype=torch.bool, device=self._device
        )
        position_ids = torch.zeros(
            (batch_size, max_prompt_len), dtype=torch.long, device=self._device
        )
        seq_lengths: list[int] = [len(ids) for _, _, ids in prompts]

        for row, (_, _, ids) in enumerate(prompts):
            seq_len = len(ids)
            pad_len = max_prompt_len - seq_len
            input_ids[row, pad_len:] = torch.tensor(
                ids, dtype=torch.long, device=self._device
            )
            valid_mask[row, pad_len:] = True
            position_ids[row, pad_len:] = torch.arange(
                seq_len, dtype=torch.long, device=self._device
            )

        causal = torch.tril(
            torch.ones(
                (max_prompt_len, max_prompt_len), dtype=torch.bool, device=self._device
            )
        )
        eye = torch.eye(max_prompt_len, dtype=torch.bool, device=self._device)
        prefill_mask = (
            (causal.unsqueeze(0) & valid_mask.unsqueeze(1))
            | (~valid_mask.unsqueeze(2) & eye.unsqueeze(0))
        ).unsqueeze(1)

        generated_ids: list[list[int]] = [[] for _ in range(batch_size)]
        active_orig = [row for row, length in enumerate(seq_lengths) if length < self.max_length]
        greedy = not do_sample or temperature <= 0.0

        if active_orig:
            with torch.inference_mode(), self._autocast_context():
                logits, past_kv = self.model.forward_with_cache(
                    input_ids,
                    position_ids=position_ids,
                    attention_mask=prefill_mask,
                )
                if len(active_orig) < batch_size:
                    init_idx = torch.tensor(
                        active_orig, dtype=torch.long, device=self._device
                    )
                    logits = logits.index_select(0, init_idx)
                    valid_mask = valid_mask.index_select(0, init_idx)
                    past_kv = [
                        (k.index_select(0, init_idx), v.index_select(0, init_idx))
                        for k, v in past_kv
                    ]
                next_logits = logits[:, -1, :]

                for step in range(max_gen):
                    if greedy:
                        sampled = next_logits.argmax(dim=-1).tolist()
                    else:
                        sampled = [
                            self._sample_next_token(
                                next_logits[slot],
                                do_sample=do_sample,
                                temperature=temperature,
                                top_k=top_k,
                            )
                            for slot in range(len(active_orig))
                        ]

                    keep_slots: list[int] = []
                    next_active_orig: list[int] = []
                    step_tokens_list: list[int] = []
                    step_pos_list: list[int] = []

                    for slot, orig_row in enumerate(active_orig):
                        next_token = int(sampled[slot])
                        if next_token in stop_token_ids:
                            continue
                        generated_ids[orig_row].append(next_token)
                        seq_lengths[orig_row] += 1

                        if seq_lengths[orig_row] >= self.max_length:
                            continue
                        if stop_sequences:
                            decoded_so_far = self.tok_decode(
                                generated_ids[orig_row], skip_special_tokens=True
                            )
                            if _earliest_stop(decoded_so_far, stop_sequences) is not None:
                                continue

                        keep_slots.append(slot)
                        next_active_orig.append(orig_row)
                        step_tokens_list.append(next_token)
                        step_pos_list.append(seq_lengths[orig_row] - 1)

                    if not keep_slots or step + 1 >= max_gen:
                        break

                    if len(keep_slots) < len(active_orig):
                        keep_idx = torch.tensor(
                            keep_slots, dtype=torch.long, device=self._device
                        )
                        valid_mask = valid_mask.index_select(0, keep_idx)
                        past_kv = [
                            (k.index_select(0, keep_idx), v.index_select(0, keep_idx))
                            for k, v in past_kv
                        ]

                    active_orig = next_active_orig
                    valid_mask = torch.cat(
                        (
                            valid_mask,
                            torch.ones(
                                (len(active_orig), 1),
                                dtype=torch.bool,
                                device=self._device,
                            ),
                        ),
                        dim=1,
                    )
                    decode_mask = valid_mask[:, None, None, :]
                    step_pos = torch.tensor(
                        step_pos_list, dtype=torch.long, device=self._device
                    ).unsqueeze(1)
                    step_tokens = torch.tensor(
                        step_tokens_list, dtype=torch.long, device=self._device
                    ).unsqueeze(1)
                    logits, past_kv = self.model.forward_with_cache(
                        step_tokens,
                        past_key_values=past_kv,
                        position_ids=step_pos,
                        attention_mask=decode_mask,
                    )
                    next_logits = logits[:, -1, :]

        texts: list[str] = []
        for row, (_, context, _) in enumerate(prompts):
            text = self.tok_decode(generated_ids[row], skip_special_tokens=True)
            if stop_sequences and text:
                hit = _earliest_stop(text, stop_sequences)
                if hit is not None:
                    text = text[:hit]
            if context.endswith("<assistant>"):
                text = text.strip()
            texts.append(text)
        return texts

    def _run_generate_batch_with_oom_backoff(
        self,
        prompts: list[tuple[int, str, list[int]]],
        *,
        max_gen: int,
        do_sample: bool,
        temperature: float,
        top_k: int,
        stop_sequences: list[str],
        stop_token_ids: set[int],
    ) -> list[str]:
        try:
            return self._generate_batch_with_cache(
                prompts,
                max_gen=max_gen,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                stop_sequences=stop_sequences,
                stop_token_ids=stop_token_ids,
            )
        except torch.OutOfMemoryError:
            if len(prompts) <= 1 or self._device.type != "cuda":
                raise
            torch.cuda.empty_cache()
            mid = len(prompts) // 2
            logger.warning(
                "CUDA OOM generating batch size {}; splitting into {} + {}",
                len(prompts),
                mid,
                len(prompts) - mid,
            )
            return self._run_generate_batch_with_oom_backoff(
                prompts[:mid],
                max_gen=max_gen,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                stop_sequences=stop_sequences,
                stop_token_ids=stop_token_ids,
            ) + self._run_generate_batch_with_oom_backoff(
                prompts[mid:],
                max_gen=max_gen,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                stop_sequences=stop_sequences,
                stop_token_ids=stop_token_ids,
            )

    def generate_until(
        self, requests: list[_Instance], disable_tqdm: bool = False
    ) -> list[str]:
        if not requests:
            return []

        eos_id = self.sp_tokenizer.eos_id()
        unk_id = self.sp_tokenizer.unk_id()
        role_stop_ids = {
            tid
            for role in _CHAT_ROLE_TOKENS
            if (tid := self.sp_tokenizer.piece_to_id(role)) != unk_id and tid >= 0
        }
        stop_token_ids = {eos_id, *role_stop_ids}

        groups: dict[
            tuple[int, bool, float, int, tuple[str, ...]],
            list[tuple[int, str, dict[str, Any], list[int]]],
        ] = {}
        for req_idx, request in enumerate(requests):
            context, raw_gen_kwargs = request.args
            gen_kwargs = dict(raw_gen_kwargs or {})

            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]
            stop_sequences = [s for s in until if isinstance(s, str) and s]

            raw_max_gen = gen_kwargs.get("max_gen_toks")
            if raw_max_gen is None:
                raw_max_gen = gen_kwargs.get("max_new_tokens")
            max_gen = int(self._max_gen_toks if raw_max_gen is None else raw_max_gen)
            do_sample = bool(gen_kwargs.get("do_sample", False))
            temperature = float(gen_kwargs.get("temperature", 1.0))
            top_k = int(gen_kwargs.get("top_k", 0))

            context_ids = self.tok_encode(context)
            max_ctx = max(1, self.max_length - max(1, max_gen))
            if len(context_ids) > max_ctx:
                context_ids = context_ids[-max_ctx:]

            key = (max_gen, do_sample, temperature, top_k, tuple(stop_sequences))
            groups.setdefault(key, []).append(
                (req_idx, context, dict(raw_gen_kwargs or {}), context_ids)
            )

        outputs = [""] * len(requests)
        with tqdm(
            total=len(requests),
            desc="Running generate_until requests",
            disable=disable_tqdm,
        ) as progress:
            for (max_gen, do_sample, temperature, top_k, stop_tuple), entries in groups.items():
                # Sort descending by length so prompts of similar length share each batch.
                ordered = sorted(entries, key=lambda item: len(item[3]), reverse=True)
                stop_sequences = list(stop_tuple)
                for start in range(0, len(ordered), self._batch_size):
                    chunk = ordered[start : start + self._batch_size]
                    batch_inputs = [
                        (req_idx, context, ctx_ids)
                        for req_idx, context, _, ctx_ids in chunk
                    ]
                    batch_texts = self._run_generate_batch_with_oom_backoff(
                        batch_inputs,
                        max_gen=max_gen,
                        do_sample=do_sample,
                        temperature=temperature,
                        top_k=top_k,
                        stop_sequences=stop_sequences,
                        stop_token_ids=stop_token_ids,
                    )
                    for (req_idx, context, raw_kwargs, _), text in zip(
                        chunk, batch_texts, strict=True
                    ):
                        self.cache_hook.add_partial(
                            "generate_until", (context, raw_kwargs), text
                        )
                        outputs[req_idx] = text
                    progress.update(len(chunk))

        return outputs


def _earliest_stop(text: str, stop_sequences: list[str]) -> int | None:
    positions = [text.find(seq) for seq in stop_sequences]
    valid = [pos for pos in positions if pos >= 0]
    return min(valid) if valid else None
