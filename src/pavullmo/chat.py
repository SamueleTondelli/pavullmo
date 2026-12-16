"""Interactive and single-prompt chat CLI for SFT-tuned PavuLLMo checkpoints."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
import sys
from typing import Any

import sentencepiece as spm
import torch

from model import DecoderTransformer, StaticKVCache
from pavullmo.generate import load_model


DEFAULT_SYSTEM_PROMPT = (
    "Sei un assistente AI utile, accurato e naturale. "
    "Rispondi in italiano in modo chiaro e pertinente."
)
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_K = 50
DEFAULT_TOP_P = 0.9
DEFAULT_REPETITION_PENALTY = 1.0
ROLES = ("system", "user", "assistant")


def resolve_model_and_checkpoint(
    model_path: Path,
    checkpoint: Path | None = None,
) -> tuple[Path, Path | None]:
    """Allow passing either a run directory (with optional --checkpoint) or a direct .pt file."""
    expanded = model_path.expanduser()
    if expanded.is_file():
        if checkpoint is not None:
            raise ValueError(
                "pass either a checkpoint file as model_path or --checkpoint, not both"
            )
        return expanded.parent, expanded
    return model_path, checkpoint


def validate_chat_tokenizer(
    tokenizer: spm.SentencePieceProcessor,
    expected_vocab_size: int,
) -> dict[str, int]:
    """Validate vocabulary size and required SFT special/role tokens."""
    vocab_size = tokenizer.vocab_size()
    if vocab_size != expected_vocab_size:
        raise ValueError(
            f"tokenizer vocabulary size {vocab_size} does not match "
            f"checkpoint vocabulary size {expected_vocab_size}"
        )
    unk_id = tokenizer.unk_id()
    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()
    pad_id = tokenizer.pad_id()
    if bos_id < 0 or eos_id < 0:
        raise ValueError("tokenizer must define both BOS and EOS tokens")

    special_ids = {
        "unk": unk_id,
        "bos": bos_id,
        "eos": eos_id,
        "pad": pad_id,
    }
    for role in ROLES:
        role_id = tokenizer.piece_to_id(f"<{role}>")
        if role_id < 0 or role_id == unk_id:
            raise ValueError(f"tokenizer does not define <{role}>")
        special_ids[role] = role_id
    return special_ids


def build_chat_prompt_ids(
    tokenizer: spm.SentencePieceProcessor,
    special_ids: dict[str, int],
    history: Sequence[dict[str, str]],
    *,
    system_prompt: str | None = None,
) -> list[int]:
    """Format conversation history into token IDs matching src/dataset/sft-dataset/tokenize_sft.py."""
    token_ids = [special_ids["bos"]]
    if system_prompt and system_prompt.strip():
        sys_ids = tokenizer.encode(f"\n{system_prompt.strip()}\n", out_type=int)
        token_ids.extend([special_ids["system"], *sys_ids])
    for message in history:
        role = message["role"]
        if role not in special_ids:
            raise ValueError(f"unsupported message role: {role!r}")
        content = message["content"].strip()
        content_ids = tokenizer.encode(f"\n{content}\n", out_type=int) if content else []
        token_ids.extend([special_ids[role], *content_ids])
    token_ids.append(special_ids["assistant"])
    return token_ids


def trim_history_to_fit(
    tokenizer: spm.SentencePieceProcessor,
    special_ids: dict[str, int],
    history: Sequence[dict[str, str]],
    sequence_length: int,
    *,
    system_prompt: str | None = None,
    min_response_tokens: int = 1,
) -> tuple[list[dict[str, str]], list[int], int]:
    """Drop oldest (user, assistant) pairs until prompt fits within sequence_length."""
    trimmed = [dict(msg) for msg in history]
    dropped_turns = 0
    prompt_ids = build_chat_prompt_ids(
        tokenizer, special_ids, trimmed, system_prompt=system_prompt
    )
    while len(prompt_ids) + min_response_tokens > sequence_length and len(trimmed) >= 3:
        trimmed = trimmed[2:]
        dropped_turns += 1
        prompt_ids = build_chat_prompt_ids(
            tokenizer, special_ids, trimmed, system_prompt=system_prompt
        )
    if len(prompt_ids) >= sequence_length:
        raise ValueError(
            f"prompt uses {len(prompt_ids)} tokens, leaving no room within "
            f"model context length {sequence_length}; shorten the prompt or system message"
        )
    return trimmed, prompt_ids, dropped_turns


def sample_next_token(
    logits: torch.Tensor,
    *,
    blocked_ids: set[int],
    generated_ids: Sequence[int],
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    generator: torch.Generator | None = None,
) -> int:
    """Apply blocking, repetition penalty, temperature, top-k, and top-p sampling."""
    scores = logits.float().clone()

    if repetition_penalty > 1.0 and generated_ids:
        seen_ids = sorted(set(generated_ids))
        idx_tensor = torch.tensor(seen_ids, dtype=torch.long, device=scores.device)
        selected = scores[idx_tensor]
        scores[idx_tensor] = torch.where(
            selected > 0,
            selected / repetition_penalty,
            selected * repetition_penalty,
        )

    for token_id in blocked_ids:
        if 0 <= token_id < scores.numel():
            scores[token_id] = -torch.inf

    if temperature == 0.0:
        return int(torch.argmax(scores).item())

    scores = scores / temperature

    if 0 < top_k < scores.numel():
        cutoff = torch.topk(scores, top_k).values[-1]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cumulative_probs - sorted_probs) >= top_p
        remove_mask[0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, -torch.inf)
        scores = torch.full_like(scores, -torch.inf)
        scores.scatter_(0, sorted_indices, sorted_logits)

    probabilities = torch.softmax(scores, dim=-1)
    return int(torch.multinomial(probabilities, num_samples=1, generator=generator).item())


@torch.inference_mode()
def generate_reply(
    model: DecoderTransformer,
    tokenizer: spm.SentencePieceProcessor,
    special_ids: dict[str, int],
    history: Sequence[dict[str, str]],
    device: torch.device,
    sequence_length: int,
    *,
    system_prompt: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    top_p: float = DEFAULT_TOP_P,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    generator: torch.Generator | None = None,
) -> tuple[str, list[dict[str, str]], int]:
    """Generate one assistant reply from conversation history, stopping on EOS or <user>."""
    trimmed_history, token_ids, dropped_turns = trim_history_to_fit(
        tokenizer,
        special_ids,
        history,
        sequence_length,
        system_prompt=system_prompt,
        min_response_tokens=1,
    )
    stop_ids = {special_ids["eos"], special_ids["user"]}
    blocked_ids = {
        tid
        for tid in (
            special_ids["unk"],
            special_ids["bos"],
            special_ids["pad"],
            special_ids["system"],
            special_ids["assistant"],
        )
        if tid >= 0
    }

    generated_ids: list[int] = []
    available_tokens = sequence_length - len(token_ids)
    step_budget = min(max_new_tokens, available_tokens)
    autocast_context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else nullcontext()
    )

    with autocast_context:
        if isinstance(model, DecoderTransformer):
            kv_cache = StaticKVCache.for_model(model, batch_size=1, device=device)
            prompt_tensor = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
            cache_pos = torch.arange(len(token_ids), dtype=torch.long, device=device)
            logits = model(
                prompt_tensor,
                kv_cache=kv_cache,
                cache_pos=cache_pos,
                last_token_only=True,
            )[0, -1]
            token_buf = torch.empty((1, 1), dtype=torch.long, device=device)
            pos_buf = torch.empty((1,), dtype=torch.long, device=device)
            for step_idx in range(step_budget):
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
                    break
                generated_ids.append(next_token)
                if step_idx + 1 < step_budget:
                    pos = len(token_ids) + len(generated_ids) - 1
                    token_buf.fill_(next_token)
                    pos_buf.fill_(pos)
                    logits = model(
                        token_buf, kv_cache=kv_cache, cache_pos=pos_buf
                    )[0, -1]
        else:
            for _ in range(step_budget):
                input_ids = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
                logits = model(input_ids)[0, -1]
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
                    break
                token_ids.append(next_token)
                generated_ids.append(next_token)

    reply = tokenizer.decode(generated_ids).strip()
    return reply, trimmed_history, dropped_turns


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chat interactively (or run a single prompt) with an SFT PavuLLMo checkpoint."
    )
    parser.add_argument(
        "model_path",
        type=Path,
        help="Saved run directory (e.g. artifacts/runs/<name>) or direct .pt checkpoint file",
    )
    parser.add_argument(
        "tokenizer",
        type=Path,
        help="Path to SentencePiece tokenizer.model",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Specific checkpoint path (absolute or relative to model_path)",
    )
    sys_group = parser.add_mutually_exclusive_group()
    sys_group.add_argument(
        "--system",
        type=str,
        default=None,
        help="Optional system prompt prepended to the conversation",
    )
    sys_group.add_argument(
        "--default-system",
        action="store_true",
        help="Use the default Italian assistant system prompt",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run a single non-interactive prompt and exit",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"Maximum tokens to generate per reply (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature; 0 uses greedy decoding (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Top-k cutoff; 0 disables top-k filtering (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        help=f"Nucleus top-p threshold in (0, 1] (default: {DEFAULT_TOP_P})",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=DEFAULT_REPETITION_PENALTY,
        help=f"Repetition penalty >= 1.0 (default: {DEFAULT_REPETITION_PENALTY})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible sampling",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution device (default: auto)",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable torch.compile CUDA graph decode acceleration in interactive mode",
    )

    args = parser.parse_args(argv)
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    if args.temperature < 0.0:
        parser.error("--temperature must be >= 0.0")
    if args.top_k < 0:
        parser.error("--top-k must be >= 0")
    if not (0.0 < args.top_p <= 1.0):
        parser.error("--top-p must be in (0.0, 1.0]")
    if args.repetition_penalty < 1.0:
        parser.error("--repetition-penalty must be >= 1.0")
    return args


def _select_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    return torch.device(choice)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    device = _select_device(args.device)
    model_dir, checkpoint_path = resolve_model_and_checkpoint(args.model_path, args.checkpoint)

    tokenizer_path = args.tokenizer.expanduser().resolve()
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_path}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))

    model, vocab_size, sequence_length = load_model(
        model_dir, device, checkpoint=checkpoint_path
    )
    special_ids = validate_chat_tokenizer(tokenizer, vocab_size)

    generator: torch.Generator | None = None
    if args.seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed)

    system_prompt: str | None = (
        DEFAULT_SYSTEM_PROMPT if args.default_system else args.system
    )

    if args.prompt is not None:
        user_text = args.prompt.strip()
        if not user_text:
            raise ValueError("--prompt cannot be empty")
        reply, _, _ = generate_reply(
            model,
            tokenizer,
            special_ids,
            [{"role": "user", "content": user_text}],
            device,
            sequence_length,
            system_prompt=system_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            generator=generator,
        )
        print(reply)
        return 0

    from pavullmo.inference import ChatEngine

    engine = ChatEngine(
        model,
        tokenizer,
        device,
        model_name=model_dir.name,
        checkpoint_path=checkpoint_path or model_dir,
        compile_decode=not args.no_compile,
    )
    print(
        f"SFT chat ready (seq_len={sequence_length}, device={device}, compiled={engine.compiled}). "
        "Commands: /reset, /system [text], /history, /quit (or Ctrl-D)."
    )
    if system_prompt:
        print(f"System> {system_prompt}")

    history: list[dict[str, str]] = []
    while True:
        try:
            raw_input = input("\nUser> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        user_text = raw_input.strip()
        if not user_text:
            continue
        if user_text in {"/quit", "/exit"}:
            break
        if user_text in {"/reset", "/clear"}:
            history.clear()
            engine.reset_cache()
            print("[history cleared]")
            continue
        if user_text == "/history":
            if not history:
                print("[history empty]")
            else:
                for idx, msg in enumerate(history, start=1):
                    print(f"[{idx}] {msg['role']}: {msg['content']}")
            continue
        if user_text == "/system" or user_text.startswith("/system "):
            new_sys = user_text[len("/system") :].strip()
            system_prompt = new_sys or None
            print(f"[system prompt {'updated' if system_prompt else 'cleared'}]")
            continue

        candidate_history = [*history, {"role": "user", "content": user_text}]
        try:
            parts: list[str] = []
            last_chunk = None
            printed_header = False
            for chunk in engine.stream_reply(
                candidate_history,
                system_prompt=system_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                generator=generator,
            ):
                if not printed_header:
                    if chunk.dropped_turns:
                        print(
                            f"[trimmed {chunk.dropped_turns} older turn(s) to fit context={sequence_length}]"
                        )
                    print("Assistant> ", end="", flush=True)
                    printed_header = True
                if chunk.delta:
                    print(chunk.delta, end="", flush=True)
                    parts.append(chunk.delta)
                last_chunk = chunk
            print()
        except ValueError as error:
            print(f"Error: {error}")
            continue

        reply = "".join(parts).strip()
        if last_chunk is not None:
            print(
                f"[{last_chunk.generated_tokens} tok | TTFT {last_chunk.ttft_s * 1000:.0f} ms | "
                f"{last_chunk.tokens_per_sec:.1f} tok/s]"
            )
            trimmed_history = last_chunk.trimmed_history
        else:
            trimmed_history = candidate_history
        history = [*trimmed_history, {"role": "assistant", "content": reply}]

    return 0


if __name__ == "__main__":
    sys.exit(main())
