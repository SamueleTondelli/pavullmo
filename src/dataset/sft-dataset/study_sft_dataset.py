"""Study an SFT dataset: special tokens, category filtering, and context-length plots."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata
from typing import Any

import pyarrow.parquet as pq
import sentencepiece as spm
from tqdm import tqdm


def _get_plt() -> Any:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(__file__).resolve().parents[3] / "artifacts" / "cache" / "matplotlib"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TOKENIZER = PROJECT_ROOT / "artifacts" / "tokenizers" / "16k" / "tokenizer.model"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "exploration" / "sft_study"
DEFAULT_CONTEXT_LENGTHS = (512, 1024, 2048, 4096)
DEFAULT_SUSPECT_PATTERN = (
    r"traduz|translat|ingles|english|lingue|foreign|bilingu|frances|tedesc|spagnol"
)
ROLES = ("system", "user", "assistant")
IGNORED_DATA_FILENAMES = frozenset(
    {
        "metadata.json",
        "download_inspection.json",
        "filter_download_summary.json",
        ".download_state.json",
        ".filtered_download_state.json",
    }
)
ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "model": "assistant",
    "system": "system",
}

RESERVED_TAG_RE = re.compile(r"<(?:system|user|assistant|s|/s|bos|eos|pad|unk)>")
FOREIGN_SPECIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\|[^|\s<>]{1,40}\|>"),
    re.compile(r"<<SYS>>|<</SYS>>"),
    re.compile(
        r"\[/?(?:INST|SYS|BOS|EOS|SEP|CLS|PAD|UNK|MASK|THINK|TOOL_CALL|TOOL_RESULT)\]"
    ),
    re.compile(
        r"<(?:think|/think|tool_call|/tool_call|tool_response|/tool_response|"
        r"eot_id|start_header_id|end_header_id)>"
    ),
)

_WORKER_SP: spm.SentencePieceProcessor | None = None
_WORKER_BYTE_IDS: frozenset[int] = frozenset()
_WORKER_ROLE_IDS: dict[str, int] = {}
_WORKER_CONTEXT_LENGTHS: tuple[int, ...] = DEFAULT_CONTEXT_LENGTHS
_WORKER_CHAR_BYTE_CACHE: dict[str, bool] = {}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def _write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _has_hidden_segment(rel_path: Path) -> bool:
    return any(part.startswith(".") for part in rel_path.parts)


def discover_data_files(input_path: Path) -> list[Path]:
    """Locate Parquet, JSONL, or JSON data files from a file or directory."""
    resolved = input_path.expanduser().resolve()
    if resolved.is_file():
        return [resolved]
    if not resolved.is_dir():
        raise FileNotFoundError(f"SFT dataset input not found: {resolved}")

    parquets: list[Path] = []
    jsonls: list[Path] = []
    jsons: list[Path] = []
    for path in sorted(resolved.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(resolved)
        if _has_hidden_segment(rel) or path.name in IGNORED_DATA_FILENAMES:
            continue
        lower = path.name.lower()
        if lower.endswith(".parquet"):
            parquets.append(path)
        elif lower.endswith(".jsonl") or lower.endswith(".jsonl.gz"):
            jsonls.append(path)
        elif lower.endswith(".json"):
            jsons.append(path)

    for group in (parquets, jsonls, jsons):
        if group:
            return group
    raise FileNotFoundError(f"No Parquet/JSONL/JSON data files found in {resolved}")


def _inspect_schema_and_rows(
    first_file: Path,
) -> tuple[dict[str, str], int | None]:
    lower = first_file.name.lower()
    if lower.endswith(".parquet"):
        pf = pq.ParquetFile(first_file)
        schema = {field.name: str(field.type) for field in pf.schema_arrow}
        return schema, int(pf.metadata.num_rows) if pf.metadata else None
    if lower.endswith(".jsonl") or lower.endswith(".jsonl.gz"):
        opener = gzip.open if lower.endswith(".gz") else open
        with opener(first_file, "rt", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    return {str(k): type(v).__name__ for k, v in obj.items()}, None
                raise ValueError(f"Expected JSON object rows in {first_file}")
        return {}, 0
    data = json.loads(first_file.read_text(encoding="utf-8"))
    if isinstance(data, list):
        if data and isinstance(data[0], dict):
            return {str(k): type(v).__name__ for k, v in data[0].items()}, len(data)
        return {}, len(data)
    raise ValueError(f"Unsupported JSON root type in {first_file}: {type(data).__name__}")


def detect_columns(
    files: Sequence[Path],
    *,
    messages_column: str | None = None,
    topic_column: str | None = None,
    sub_topic_column: str | None = None,
) -> tuple[dict[str, str], str, str | None, str | None, int | None]:
    """Detect dataset schema, messages/topic/sub_topic columns, and Parquet row count."""
    schema, first_rows = _inspect_schema_and_rows(files[0])
    total_parquet_rows: int | None = None
    if all(f.name.lower().endswith(".parquet") for f in files):
        total_parquet_rows = 0
        for f in files:
            pf = pq.ParquetFile(f)
            if pf.metadata is not None:
                total_parquet_rows += int(pf.metadata.num_rows)
    elif first_rows is not None and len(files) == 1:
        total_parquet_rows = first_rows

    available = list(schema.keys())
    if messages_column is not None:
        if schema and messages_column not in schema:
            raise ValueError(
                f"messages column {messages_column!r} not found in schema {available}"
            )
        resolved_messages = messages_column
    else:
        resolved_messages = next(
            (c for c in ("messages", "conversations") if c in schema),
            "",
        )
        if not resolved_messages:
            raise ValueError(
                f"Could not auto-detect messages column in {available}; pass --messages-column"
            )

    if topic_column is not None:
        if topic_column == "":
            resolved_topic = None
        elif schema and topic_column not in schema:
            raise ValueError(
                f"topic column {topic_column!r} not found in schema {available}"
            )
        else:
            resolved_topic = topic_column
    else:
        resolved_topic = next(
            (c for c in ("topic", "category", "domain", "macro_category") if c in schema),
            None,
        )

    if sub_topic_column is not None:
        if sub_topic_column == "":
            resolved_sub_topic = None
        elif schema and sub_topic_column not in schema:
            raise ValueError(
                f"sub-topic column {sub_topic_column!r} not found in schema {available}"
            )
        else:
            resolved_sub_topic = sub_topic_column
    else:
        resolved_sub_topic = next(
            (
                c
                for c in ("sub_topic", "subtopic", "subcategory", "sub_category", "task")
                if c in schema
            ),
            None,
        )

    return schema, resolved_messages, resolved_topic, resolved_sub_topic, total_parquet_rows


def _iter_row_batches(
    files: Sequence[Path],
    columns: Sequence[str],
    batch_size: int,
) -> Iterator[list[dict[str, Any]]]:
    for path in files:
        lower = path.name.lower()
        if lower.endswith(".parquet"):
            pf = pq.ParquetFile(path)
            present = [c for c in columns if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=batch_size, columns=present):
                yield batch.to_pylist()
        elif lower.endswith(".jsonl") or lower.endswith(".jsonl.gz"):
            opener = gzip.open if lower.endswith(".gz") else open
            chunk: list[dict[str, Any]] = []
            with opener(path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        raise ValueError(f"Expected JSON object row in {path}")
                    chunk.append(obj)
                    if len(chunk) >= batch_size:
                        yield chunk
                        chunk = []
            if chunk:
                yield chunk
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError(f"Expected JSON list in {path}")
            for start in range(0, len(data), batch_size):
                yield data[start : start + batch_size]


def normalize_messages(raw_messages: Any) -> tuple[list[dict[str, str]] | None, str | None]:
    """Normalize OpenAI or ShareGPT message lists into [{'role': ..., 'content': ...}]."""
    if hasattr(raw_messages, "as_py"):
        raw_messages = raw_messages.as_py()
    if isinstance(raw_messages, str):
        try:
            raw_messages = json.loads(raw_messages)
        except json.JSONDecodeError:
            return None, "invalid_messages_json"
    if not isinstance(raw_messages, list):
        return None, "messages_not_a_list"
    if not raw_messages:
        return None, "empty_messages_list"

    normalized: list[dict[str, str]] = []
    for item in raw_messages:
        if hasattr(item, "as_py"):
            item = item.as_py()
        if not isinstance(item, dict):
            return None, "message_not_an_object"
        if "role" in item or "content" in item:
            raw_role = item.get("role")
            raw_content = item.get("content")
        elif "from" in item or "value" in item:
            raw_role = item.get("from")
            raw_content = item.get("value")
        else:
            return None, "message_missing_role_or_content"

        if not isinstance(raw_role, str) or not raw_role.strip():
            return None, "invalid_role_value"
        role_key = raw_role.strip().lower()
        role = ROLE_ALIASES.get(role_key, role_key)

        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            return None, "non_string_content"

        normalized.append({"role": role, "content": content})
    return normalized, None


def _snippet(text: str, start: int, end: int, radius: int = 45) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    excerpt = " ".join(text[lo:hi].split())
    if lo > 0:
        excerpt = "..." + excerpt
    if hi < len(text):
        excerpt = excerpt + "..."
    return excerpt


def _audit_structure(messages: Sequence[dict[str, str]]) -> tuple[list[str], bool]:
    """Return structural error codes matching tokenize_sft.validate_messages."""
    errors: set[str] = set()
    previous_role: str | None = None
    assistant_count = 0
    for index, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        if role not in ROLES:
            errors.add("unexpected_role")
        if not content.strip():
            errors.add("empty_content")
        if role == "system" and index != 0:
            errors.add("system_not_first")
        if role == "user" and previous_role not in {None, "system", "assistant"}:
            errors.add("consecutive_user")
        if role == "assistant" and previous_role != "user":
            errors.add("assistant_without_user")
        if role == "assistant":
            assistant_count += 1
        previous_role = role
    if assistant_count == 0:
        errors.add("no_assistant_turn")
    if previous_role != "assistant":
        errors.add("not_ending_with_assistant")
    ordered = sorted(errors)
    return ordered, len(ordered) == 0


def _init_worker(tokenizer_path: str, context_lengths: tuple[int, ...]) -> None:
    global _WORKER_SP, _WORKER_BYTE_IDS, _WORKER_ROLE_IDS, _WORKER_CONTEXT_LENGTHS, _WORKER_CHAR_BYTE_CACHE
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
    _WORKER_SP = sp
    _WORKER_BYTE_IDS = frozenset(i for i in range(sp.vocab_size()) if sp.is_byte(i))
    _WORKER_ROLE_IDS = {role: sp.piece_to_id(f"<{role}>") for role in ROLES}
    _WORKER_CONTEXT_LENGTHS = context_lengths
    _WORKER_CHAR_BYTE_CACHE = {}


def _char_triggers_byte_fallback(
    sp: spm.SentencePieceProcessor,
    byte_ids: frozenset[int],
    cache: dict[str, bool],
    ch: str,
) -> bool:
    cached = cache.get(ch)
    if cached is not None:
        return cached
    triggered = any(tid in byte_ids for tid in sp.encode(ch, out_type=int))
    cache[ch] = triggered
    return triggered


def _encode_messages_slice(
    encoded_turns: Sequence[tuple[str, int]],
    *,
    has_assistant: bool,
) -> tuple[int, int]:
    """Compute (total_tokens, assistant_target_tokens) for encoded [(role, content_len), ...]."""
    total = 2  # BOS + EOS
    assistant_targets = 1 if has_assistant else 0  # EOS is supervised when assistant exists
    for role, content_len in encoded_turns:
        step = 1 + content_len
        total += step
        if role == "assistant":
            assistant_targets += step
    return total, assistant_targets


def _process_row_with_sp(
    row: dict[str, Any],
    *,
    messages_col: str,
    topic_col: str | None,
    sub_topic_col: str | None,
    sp: spm.SentencePieceProcessor,
    byte_ids: frozenset[int],
    context_lengths: tuple[int, ...],
    char_cache: dict[str, bool],
) -> dict[str, Any]:
    raw_topic = row.get(topic_col) if topic_col else None
    raw_sub = row.get(sub_topic_col) if sub_topic_col else None
    topic = (
        (str(raw_topic).strip() or "(missing)") if raw_topic is not None else "(missing)"
    ) if topic_col else None
    sub_topic = (
        (str(raw_sub).strip() or "(missing)") if raw_sub is not None else "(missing)"
    ) if sub_topic_col else None

    messages, norm_err = normalize_messages(row.get(messages_col))
    if messages is None:
        return {
            "topic": topic,
            "sub_topic": sub_topic,
            "norm_err": norm_err,
        }

    struct_errors, is_valid_sft = _audit_structure(messages)
    unk_id = sp.unk_id()

    role_msg_counts: Counter[str] = Counter()
    candidate_hits: dict[tuple[str, str], tuple[int, list[str]]] = {}
    unk_tokens = 0
    byte_fallback_tokens = 0
    content_tokens = 0
    replacement_chars = 0
    control_chars = 0
    conv_byte_chars: Counter[str] = Counter()

    encoded_turns: list[tuple[str, int]] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        stripped = content.strip()
        role_msg_counts[role] += 1

        # Scan for reserved tags & foreign special tokens
        seen_reserved_spans: set[tuple[int, int]] = set()
        for match in RESERVED_TAG_RE.finditer(content):
            tok = match.group(0)
            seen_reserved_spans.add(match.span())
            key = ("reserved_tag_collision", tok)
            prev_count, prev_snips = candidate_hits.get(key, (0, []))
            if len(prev_snips) < 2:
                prev_snips.append(_snippet(content, match.start(), match.end()))
            candidate_hits[key] = (prev_count + 1, prev_snips)

        for pattern in FOREIGN_SPECIAL_PATTERNS:
            for match in pattern.finditer(content):
                if match.span() in seen_reserved_spans:
                    continue
                tok = match.group(0)
                key = ("foreign_special_token", tok)
                prev_count, prev_snips = candidate_hits.get(key, (0, []))
                if len(prev_snips) < 2:
                    prev_snips.append(_snippet(content, match.start(), match.end()))
                candidate_hits[key] = (prev_count + 1, prev_snips)

        if "\ufffd" in content:
            replacement_chars += content.count("\ufffd")
        for ch in content:
            code = ord(ch)
            if code < 32 and ch not in ("\n", "\r", "\t"):
                control_chars += 1

        content_ids = sp.encode(f"\n{stripped}\n", out_type=int) if stripped else []
        content_len = len(content_ids)
        content_tokens += content_len
        encoded_turns.append((role, content_len))

        msg_byte_count = 0
        for tid in content_ids:
            if tid == unk_id:
                unk_tokens += 1
            if tid in byte_ids:
                byte_fallback_tokens += 1
                msg_byte_count += 1

        if msg_byte_count > 0:
            for ch in set(stripped):
                if _char_triggers_byte_fallback(sp, byte_ids, char_cache, ch):
                    conv_byte_chars[ch] += stripped.count(ch)

    assistant_count = sum(1 for role, _ in encoded_turns if role == "assistant")
    full_tokens, full_assistant_tokens = _encode_messages_slice(
        encoded_turns, has_assistant=assistant_count > 0
    )

    # First-turn slice: optional leading system + first user + following first assistant
    has_leading_system = bool(encoded_turns and encoded_turns[0][0] == "system")
    first_slice: list[tuple[str, int]] = []
    idx = 0
    if has_leading_system:
        first_slice.append(encoded_turns[0])
        idx = 1
    first_user_idx = next(
        (i for i in range(idx, len(encoded_turns)) if encoded_turns[i][0] == "user"),
        None,
    )
    first_asst_idx: int | None = None
    if first_user_idx is not None:
        first_asst_idx = next(
            (
                i
                for i in range(first_user_idx + 1, len(encoded_turns))
                if encoded_turns[i][0] == "assistant"
            ),
            None,
        )
    if first_user_idx is not None and first_asst_idx is not None:
        first_slice.extend(encoded_turns[first_user_idx : first_asst_idx + 1])
        first_turn_tokens, first_turn_assistant_tokens = _encode_messages_slice(
            first_slice, has_assistant=True
        )
    else:
        first_turn_tokens = full_tokens
        first_turn_assistant_tokens = full_assistant_tokens

    # Group into logical turns (user..assistant) after optional leading system
    base_tokens = 2 + (1 + encoded_turns[0][1] if has_leading_system else 0)
    turns_costs: list[tuple[int, int]] = []
    cur_total = 0
    cur_asst = 0
    for role, content_len in encoded_turns[1 if has_leading_system else 0 :]:
        step = 1 + content_len
        cur_total += step
        if role == "assistant":
            cur_asst += step
            turns_costs.append((cur_total, cur_asst))
            cur_total = 0
            cur_asst = 0

    max_fit: dict[int, tuple[int, int, int]] = {}
    for ctx_len in context_lengths:
        running_total = base_tokens
        running_asst = 0
        kept_turns = 0
        for t_total, t_asst in turns_costs:
            if running_total + t_total <= ctx_len:
                running_total += t_total
                running_asst += t_asst
                kept_turns += 1
            else:
                break
        if kept_turns == 0:
            max_fit[ctx_len] = (0, 0, 0)
        else:
            max_fit[ctx_len] = (kept_turns, running_total, running_asst + 1)

    return {
        "topic": topic,
        "sub_topic": sub_topic,
        "norm_err": None,
        "struct_errors": struct_errors,
        "is_valid_sft": is_valid_sft,
        "role_msg_counts": dict(role_msg_counts),
        "candidate_hits": candidate_hits,
        "unk_tokens": unk_tokens,
        "byte_fallback_tokens": byte_fallback_tokens,
        "content_tokens": content_tokens,
        "replacement_chars": replacement_chars,
        "control_chars": control_chars,
        "conv_byte_chars": dict(conv_byte_chars),
        "turn_count": assistant_count if assistant_count > 0 else len(encoded_turns),
        "full_tokens": full_tokens,
        "full_assistant_tokens": full_assistant_tokens,
        "first_turn_tokens": first_turn_tokens,
        "first_turn_assistant_tokens": first_turn_assistant_tokens,
        "max_fit": max_fit,
        "preview_messages": [
            {"role": m["role"], "content": " ".join(m["content"].split())[:220]}
            for m in messages[:4]
        ],
    }


def _process_batch_worker(
    payload: tuple[list[dict[str, Any]], str, str | None, str | None],
) -> list[dict[str, Any]]:
    rows, messages_col, topic_col, sub_topic_col = payload
    assert _WORKER_SP is not None
    return [
        _process_row_with_sp(
            row,
            messages_col=messages_col,
            topic_col=topic_col,
            sub_topic_col=sub_topic_col,
            sp=_WORKER_SP,
            byte_ids=_WORKER_BYTE_IDS,
            context_lengths=_WORKER_CONTEXT_LENGTHS,
            char_cache=_WORKER_CHAR_BYTE_CACHE,
        )
        for row in rows
    ]


def _quantile_sorted(sorted_vals: Sequence[int], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_distribution_stats(values: Sequence[int]) -> dict[str, float | int | None]:
    """Compute min, quantiles, max, and mean for integer sequence values."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "p99_5": None,
            "max": None,
            "mean": None,
        }
    sv = sorted(values)
    return {
        "count": len(sv),
        "min": sv[0],
        "p10": round(_quantile_sorted(sv, 0.10), 2),
        "p25": round(_quantile_sorted(sv, 0.25), 2),
        "p50": round(_quantile_sorted(sv, 0.50), 2),
        "p75": round(_quantile_sorted(sv, 0.75), 2),
        "p90": round(_quantile_sorted(sv, 0.90), 2),
        "p95": round(_quantile_sorted(sv, 0.95), 2),
        "p99": round(_quantile_sorted(sv, 0.99), 2),
        "p99_5": round(_quantile_sorted(sv, 0.995), 2),
        "max": sv[-1],
        "mean": round(sum(sv) / len(sv), 2),
    }


def _safe_pct(num: int | float, den: int | float) -> float:
    return round(100.0 * num / den, 4) if den else 0.0


def _parse_context_lengths(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--context-lengths cannot be empty")
    values = sorted({int(p) for p in parts})
    if any(v <= 1 for v in values):
        raise ValueError("All context lengths must be > 1")
    return tuple(values)


def _is_excluded(
    topic: str | None,
    sub_topic: str | None,
    *,
    exclude_topics: set[str],
    exclude_sub_topics: set[str],
    exclude_patterns: Sequence[re.Pattern[str]],
) -> bool:
    t_norm = topic.strip().casefold() if topic is not None else ""
    s_norm = sub_topic.strip().casefold() if sub_topic is not None else ""
    if topic is not None and t_norm in exclude_topics:
        return True
    if sub_topic is not None and s_norm in exclude_sub_topics:
        return True
    if exclude_patterns:
        candidates = [v for v in (topic, sub_topic) if v is not None]
        if topic is not None and sub_topic is not None:
            candidates.append(f"{topic} / {sub_topic}")
        for pat in exclude_patterns:
            if any(pat.search(c) for c in candidates):
                return True
    return False


def _make_plots(
    output_dir: Path,
    *,
    full_tokens: Sequence[int],
    first_turn_tokens: Sequence[int],
    full_assistant_tokens: Sequence[int],
    first_turn_assistant_tokens: Sequence[int],
    turn_counts: Sequence[int],
    max_fit_rows: Sequence[dict[int, tuple[int, int, int]]],
    context_lengths: tuple[int, ...],
    topic_kept_records: dict[str, list[int]],
) -> list[str]:
    written: list[str] = []
    if not full_tokens:
        return written

    full_stats = compute_distribution_stats(full_tokens)
    p99_5 = float(full_stats["p99_5"] or 0.0)
    max_full = int(full_stats["max"] or 0)
    x_upper = max(max(context_lengths), int(math.ceil(p99_5)), 64)
    ctx_colors = ["#DC2626", "#D97706", "#059669", "#7C3AED", "#0284C7", "#DB2777"]

    # 1. token_length_distribution.png
    plt = _get_plt()
    fig, (ax_hist, ax_cdf) = plt.subplots(1, 2, figsize=(14, 5.5))
    clipped_full = [v for v in full_tokens if v <= x_upper]
    clipped_first = [v for v in first_turn_tokens if v <= x_upper]
    bins = 60
    ax_hist.hist(
        clipped_full,
        bins=bins,
        range=(0, x_upper),
        alpha=0.55,
        color="#2563EB",
        label=f"Full multiturn (max={max_full:,})",
    )
    ax_hist.hist(
        clipped_first,
        bins=bins,
        range=(0, x_upper),
        alpha=0.55,
        color="#10B981",
        label=f"First turn (max={max(first_turn_tokens):,})",
    )
    for idx, ctx in enumerate(context_lengths):
        ax_hist.axvline(
            ctx,
            color=ctx_colors[idx % len(ctx_colors)],
            linestyle="--",
            linewidth=1.3,
            label=f"ctx={ctx}",
        )
    ax_hist.set_title(f"Token Length Distribution (clipped at x={x_upper:,})")
    ax_hist.set_xlabel("Tokens per conversation")
    ax_hist.set_ylabel("Conversations")
    ax_hist.legend(fontsize=8)

    sorted_full = sorted(full_tokens)
    sorted_first = sorted(first_turn_tokens)
    n_conv = len(sorted_full)
    step = max(1, n_conv // 1000)
    xs_full = [sorted_full[i] for i in range(0, n_conv, step) if sorted_full[i] <= x_upper]
    ys_full = [
        100.0 * (i + 1) / n_conv
        for i in range(0, n_conv, step)
        if sorted_full[i] <= x_upper
    ]
    xs_first = [
        sorted_first[i] for i in range(0, n_conv, step) if sorted_first[i] <= x_upper
    ]
    ys_first = [
        100.0 * (i + 1) / n_conv
        for i in range(0, n_conv, step)
        if sorted_first[i] <= x_upper
    ]
    ax_cdf.plot(xs_full, ys_full, color="#2563EB", linewidth=2.0, label="Full multiturn")
    ax_cdf.plot(xs_first, ys_first, color="#10B981", linewidth=2.0, label="First turn")
    for idx, ctx in enumerate(context_lengths):
        col = ctx_colors[idx % len(ctx_colors)]
        fit_full = _safe_pct(sum(1 for v in full_tokens if v <= ctx), n_conv)
        fit_first = _safe_pct(sum(1 for v in first_turn_tokens if v <= ctx), n_conv)
        ax_cdf.axvline(ctx, color=col, linestyle="--", linewidth=1.2)
        ax_cdf.text(
            ctx,
            min(96.0, 18.0 + idx * 14.0),
            f" {ctx}: {fit_full:.1f}% / {fit_first:.1f}%",
            color=col,
            fontsize=8,
            fontweight="bold",
        )
    ax_cdf.set_xlim(0, x_upper)
    ax_cdf.set_ylim(0, 102)
    ax_cdf.set_title("Empirical CDF (% <= context length: full / first-turn)")
    ax_cdf.set_xlabel("Tokens per conversation")
    ax_cdf.set_ylabel("Conversations fitting (%)")
    ax_cdf.grid(alpha=0.25)
    ax_cdf.legend(fontsize=9)

    fig.tight_layout()
    p1 = output_dir / "token_length_distribution.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    written.append(p1.name)

    # 2. context_fit_comparison.png
    fig, (ax_conv, ax_tok) = plt.subplots(1, 2, figsize=(14, 5.5))
    x_pos = list(range(len(context_lengths)))
    width = 0.26
    total_asst = sum(full_assistant_tokens)

    conv_full_pcts: list[float] = []
    conv_first_pcts: list[float] = []
    conv_maxfit_pcts: list[float] = []
    tok_full_pcts: list[float] = []
    tok_first_pcts: list[float] = []
    tok_maxfit_pcts: list[float] = []

    for ctx in context_lengths:
        conv_full_pcts.append(
            _safe_pct(sum(1 for v in full_tokens if v <= ctx), n_conv)
        )
        conv_first_pcts.append(
            _safe_pct(sum(1 for v in first_turn_tokens if v <= ctx), n_conv)
        )
        conv_maxfit_pcts.append(
            _safe_pct(sum(1 for mf in max_fit_rows if mf[ctx][0] >= 1), n_conv)
        )
        tok_full_pcts.append(
            _safe_pct(
                sum(
                    a
                    for v, a in zip(full_tokens, full_assistant_tokens, strict=True)
                    if v <= ctx
                ),
                total_asst,
            )
        )
        tok_first_pcts.append(
            _safe_pct(
                sum(
                    a
                    for v, a in zip(
                        first_turn_tokens, first_turn_assistant_tokens, strict=True
                    )
                    if v <= ctx
                ),
                total_asst,
            )
        )
        tok_maxfit_pcts.append(
            _safe_pct(sum(mf[ctx][2] for mf in max_fit_rows), total_asst)
        )

    for ax, series, title, ylabel in (
        (
            ax_conv,
            (conv_full_pcts, conv_first_pcts, conv_maxfit_pcts),
            "Conversations Fitting Context Window",
            "Conversations fitting (%)",
        ),
        (
            ax_tok,
            (tok_full_pcts, tok_first_pcts, tok_maxfit_pcts),
            "Assistant Target Tokens Retained",
            "Full assistant tokens retained (%)",
        ),
    ):
        bars1 = ax.bar([p - width for p in x_pos], series[0], width, label="Full multiturn", color="#2563EB")
        bars2 = ax.bar(x_pos, series[1], width, label="First turn only", color="#10B981")
        bars3 = ax.bar([p + width for p in x_pos], series[2], width, label="Max fitting turns", color="#F59E0B")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(c) for c in context_lengths])
        ax.set_ylim(0, 108)
        ax.set_xlabel("Context length")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
        for bars in (bars1, bars2, bars3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.2,
                    f"{h:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    fig.tight_layout()
    p2 = output_dir / "context_fit_comparison.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    written.append(p2.name)

    # 3. turn_count_distribution.png
    max_bucket = 10
    bucket_tokens: dict[str, list[int]] = defaultdict(list)
    for t_count, tok_len in zip(turn_counts, full_tokens, strict=True):
        label = f"{max_bucket}+" if t_count >= max_bucket else str(t_count)
        bucket_tokens[label].append(tok_len)

    ordered_labels = [str(k) for k in range(1, max_bucket) if str(k) in bucket_tokens]
    if f"{max_bucket}+" in bucket_tokens:
        ordered_labels.append(f"{max_bucket}+")
    if "0" in bucket_tokens:
        ordered_labels.insert(0, "0")

    fig, (ax_cnt, ax_len) = plt.subplots(1, 2, figsize=(14, 5.5))
    counts_per_bucket = [len(bucket_tokens[lbl]) for lbl in ordered_labels]
    ax_cnt.bar(ordered_labels, counts_per_bucket, color="#4F46E5")
    ax_cnt.set_title("Conversations by Assistant Turn Count")
    ax_cnt.set_xlabel("Assistant turns")
    ax_cnt.set_ylabel("Conversations")
    ax_cnt.grid(axis="y", alpha=0.25)

    medians = [
        float(compute_distribution_stats(bucket_tokens[lbl])["p50"] or 0.0)
        for lbl in ordered_labels
    ]
    p95s = [
        float(compute_distribution_stats(bucket_tokens[lbl])["p95"] or 0.0)
        for lbl in ordered_labels
    ]
    bx = list(range(len(ordered_labels)))
    ax_len.plot(bx, medians, marker="o", color="#2563EB", linewidth=2.0, label="Median tokens")
    ax_len.plot(bx, p95s, marker="s", color="#F59E0B", linewidth=2.0, label="p95 tokens")
    for idx, ctx in enumerate(context_lengths):
        ax_len.axhline(
            ctx,
            color=ctx_colors[idx % len(ctx_colors)],
            linestyle="--",
            linewidth=1.2,
            label=f"ctx={ctx}",
        )
    ax_len.set_xticks(bx)
    ax_len.set_xticklabels(ordered_labels)
    ax_len.set_title("Token Length vs Assistant Turn Count")
    ax_len.set_xlabel("Assistant turns")
    ax_len.set_ylabel("Full conversation tokens")
    ax_len.grid(alpha=0.25)
    ax_len.legend(fontsize=8)

    fig.tight_layout()
    p3 = output_dir / "turn_count_distribution.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    written.append(p3.name)

    # 4. top_topics.png
    if topic_kept_records:
        ref_ctx = 1024 if 1024 in context_lengths else context_lengths[0]
        ranked = sorted(
            topic_kept_records.items(),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )[:25]
        labels = [item[0] for item in reversed(ranked)]
        fits = [sum(1 for v in item[1] if v <= ref_ctx) for item in reversed(ranked)]
        overs = [sum(1 for v in item[1] if v > ref_ctx) for item in reversed(ranked)]
        meds = [
            float(compute_distribution_stats(item[1])["p50"] or 0.0)
            for item in reversed(ranked)
        ]
        fig_h = max(5.0, 0.36 * len(labels) + 1.5)
        fig, ax = plt.subplots(figsize=(12, fig_h))
        ax.barh(labels, fits, color="#10B981", label=f"<= {ref_ctx} tokens")
        ax.barh(labels, overs, left=fits, color="#EF4444", label=f"> {ref_ctx} tokens")
        max_total = max(f + o for f, o in zip(fits, overs, strict=True))
        for row_idx, (f_val, o_val, med_val) in enumerate(
            zip(fits, overs, meds, strict=True)
        ):
            ax.text(
                f_val + o_val + max_total * 0.01,
                row_idx,
                f"med={med_val:.0f}",
                va="center",
                fontsize=7.5,
            )
        ax.set_xlim(0, max_total * 1.15)
        ax.set_title(f"Top {len(labels)} Kept Topics (split at {ref_ctx} tokens)")
        ax.set_xlabel("Conversations")
        ax.legend(fontsize=9)
        fig.tight_layout()
        p4 = output_dir / "top_topics.png"
        fig.savefig(p4, dpi=160)
        plt.close(fig)
        written.append(p4.name)

    return written


def study_sft_dataset(
    *,
    input_path: Path,
    tokenizer_path: Path,
    output_dir: Path | None = None,
    messages_column: str | None = None,
    topic_column: str | None = None,
    sub_topic_column: str | None = None,
    context_lengths: tuple[int, ...] = DEFAULT_CONTEXT_LENGTHS,
    suspect_pattern: str = DEFAULT_SUSPECT_PATTERN,
    exclude_topics: Sequence[str] = (),
    exclude_sub_topics: Sequence[str] = (),
    exclude_patterns: Sequence[str] = (),
    samples_per_topic: int = 2,
    workers: int = 1,
    batch_size: int = 512,
    max_rows: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run special-token, category, and multiturn length analysis on an SFT dataset."""
    resolved_input = input_path.expanduser().resolve()
    resolved_tokenizer = tokenizer_path.expanduser().resolve()
    if not resolved_tokenizer.is_file():
        raise FileNotFoundError(f"Tokenizer model not found: {resolved_tokenizer}")

    if output_dir is None:
        resolved_output = (DEFAULT_OUTPUT_ROOT / resolved_input.name).resolve()
    else:
        resolved_output = output_dir.expanduser().resolve()

    if resolved_output.exists() and any(resolved_output.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{resolved_output} is not empty; pass --overwrite to replace its reports"
        )
    resolved_output.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=str(resolved_tokenizer))
    byte_ids = frozenset(i for i in range(sp.vocab_size()) if sp.is_byte(i))
    unk_id = sp.unk_id()

    data_files = discover_data_files(resolved_input)
    schema, msg_col, top_col, sub_col, est_rows = detect_columns(
        data_files,
        messages_column=messages_column,
        topic_column=topic_column,
        sub_topic_column=sub_topic_column,
    )
    select_cols = [c for c in (msg_col, top_col, sub_col) if c is not None]

    suspect_re = re.compile(suspect_pattern, re.IGNORECASE)
    exclude_topic_set = {t.strip().casefold() for t in exclude_topics if t.strip()}
    exclude_sub_set = {s.strip().casefold() for s in exclude_sub_topics if s.strip()}
    exclude_res = [re.compile(p, re.IGNORECASE) for p in exclude_patterns if p.strip()]

    # Global accumulators
    total_rows = 0
    norm_errors: Counter[str] = Counter()
    struct_error_counts: Counter[str] = Counter()
    valid_sft_rows = 0
    kept_rows = 0
    excluded_rows = 0

    role_msg_totals: Counter[str] = Counter()
    role_conv_totals: Counter[str] = Counter()
    candidate_totals: dict[tuple[str, str], dict[str, Any]] = {}
    total_unk_tokens = 0
    unk_convs = 0
    total_byte_tokens = 0
    byte_convs = 0
    total_content_tokens = 0
    total_replacement_chars = 0
    replacement_convs = 0
    total_control_chars = 0
    control_convs = 0
    byte_char_occ: Counter[str] = Counter()
    byte_char_convs: Counter[str] = Counter()

    # Category accumulators (all rows with valid normalized messages)
    topic_aggs: dict[str, dict[str, Any]] = {}
    sub_topic_aggs: dict[tuple[str, str], dict[str, Any]] = {}
    topic_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    suspect_sub_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Kept distribution accumulators
    kept_full_tokens: list[int] = []
    kept_first_tokens: list[int] = []
    kept_full_asst: list[int] = []
    kept_first_asst: list[int] = []
    kept_turn_counts: list[int] = []
    kept_max_fit: list[dict[int, tuple[int, int, int]]] = []
    kept_topic_lengths: dict[str, list[int]] = defaultdict(list)
    kept_turn_buckets: dict[int, list[int]] = defaultdict(list)

    def _ensure_cat(store: dict[Any, dict[str, Any]], key: Any, excluded: bool, suspect: bool) -> dict[str, Any]:
        entry = store.get(key)
        if entry is None:
            entry = {
                "excluded": excluded,
                "suspect": suspect,
                "conversations": 0,
                "valid_sft_conversations": 0,
                "turns_sum": 0,
                "full_tokens": [],
                "first_turn_tokens": [],
            }
            store[key] = entry
        return entry

    def _consume_result(res: dict[str, Any]) -> None:
        nonlocal total_rows, valid_sft_rows, kept_rows, excluded_rows
        nonlocal total_unk_tokens, unk_convs, total_byte_tokens, byte_convs
        nonlocal total_content_tokens, total_replacement_chars, replacement_convs
        nonlocal total_control_chars, control_convs

        total_rows += 1
        norm_err = res.get("norm_err")
        if norm_err is not None:
            norm_errors[norm_err] += 1
            return

        for err in res["struct_errors"]:
            struct_error_counts[err] += 1
        if res["is_valid_sft"]:
            valid_sft_rows += 1

        for role, count in res["role_msg_counts"].items():
            role_msg_totals[role] += count
            role_conv_totals[role] += 1

        for key, (occ, snips) in res["candidate_hits"].items():
            entry = candidate_totals.get(key)
            if entry is None:
                entry = {"occurrences": 0, "conversations": 0, "snippets": []}
                candidate_totals[key] = entry
            entry["occurrences"] += occ
            entry["conversations"] += 1
            for sn in snips:
                if len(entry["snippets"]) < 2:
                    entry["snippets"].append(sn)

        total_content_tokens += res["content_tokens"]
        if res["unk_tokens"] > 0:
            total_unk_tokens += res["unk_tokens"]
            unk_convs += 1
        if res["byte_fallback_tokens"] > 0:
            total_byte_tokens += res["byte_fallback_tokens"]
            byte_convs += 1
        if res["replacement_chars"] > 0:
            total_replacement_chars += res["replacement_chars"]
            replacement_convs += 1
        if res["control_chars"] > 0:
            total_control_chars += res["control_chars"]
            control_convs += 1
        for ch, occ in res["conv_byte_chars"].items():
            byte_char_occ[ch] += occ
            byte_char_convs[ch] += 1

        topic = res["topic"]
        sub_topic = res["sub_topic"]
        excluded = _is_excluded(
            topic,
            sub_topic,
            exclude_topics=exclude_topic_set,
            exclude_sub_topics=exclude_sub_set,
            exclude_patterns=exclude_res,
        )

        if topic is not None:
            t_suspect = bool(suspect_re.search(topic))
            t_entry = _ensure_cat(topic_aggs, topic, excluded=excluded, suspect=t_suspect)
            t_entry["conversations"] += 1
            t_entry["valid_sft_conversations"] += int(res["is_valid_sft"])
            t_entry["turns_sum"] += res["turn_count"]
            t_entry["full_tokens"].append(res["full_tokens"])
            t_entry["first_turn_tokens"].append(res["first_turn_tokens"])
            if len(topic_samples[topic]) < samples_per_topic:
                topic_samples[topic].append(
                    {
                        "sub_topic": sub_topic,
                        "full_tokens": res["full_tokens"],
                        "turns": res["turn_count"],
                        "preview": res["preview_messages"],
                    }
                )

        if sub_topic is not None:
            t_key = topic if topic is not None else "(none)"
            st_suspect = bool(
                suspect_re.search(sub_topic) or (topic is not None and suspect_re.search(topic))
            )
            st_entry = _ensure_cat(
                sub_topic_aggs, (t_key, sub_topic), excluded=excluded, suspect=st_suspect
            )
            st_entry["conversations"] += 1
            st_entry["valid_sft_conversations"] += int(res["is_valid_sft"])
            st_entry["turns_sum"] += res["turn_count"]
            st_entry["full_tokens"].append(res["full_tokens"])
            st_entry["first_turn_tokens"].append(res["first_turn_tokens"])
            if st_suspect:
                label = f"{t_key} / {sub_topic}"
                if len(suspect_sub_samples[label]) < samples_per_topic:
                    suspect_sub_samples[label].append(
                        {
                            "full_tokens": res["full_tokens"],
                            "turns": res["turn_count"],
                            "preview": res["preview_messages"],
                        }
                    )

        if excluded:
            excluded_rows += 1
            return

        kept_rows += 1
        kept_full_tokens.append(res["full_tokens"])
        kept_first_tokens.append(res["first_turn_tokens"])
        kept_full_asst.append(res["full_assistant_tokens"])
        kept_first_asst.append(res["first_turn_assistant_tokens"])
        kept_turn_counts.append(res["turn_count"])
        kept_max_fit.append(res["max_fit"])
        kept_turn_buckets[res["turn_count"]].append(res["full_tokens"])
        if topic is not None:
            kept_topic_lengths[topic].append(res["full_tokens"])

    def _limited_batches() -> Iterator[list[dict[str, Any]]]:
        seen = 0
        for batch in _iter_row_batches(data_files, select_cols, batch_size):
            if max_rows is not None:
                remaining = max_rows - seen
                if remaining <= 0:
                    break
                if len(batch) > remaining:
                    batch = batch[:remaining]
            seen += len(batch)
            yield batch

    total_target = min(est_rows, max_rows) if (est_rows is not None and max_rows is not None) else est_rows
    progress = tqdm(total=total_target, desc="Studying SFT conversations", unit="rows")
    try:
        if workers <= 1:
            char_cache: dict[str, bool] = {}
            for batch in _limited_batches():
                for row in batch:
                    res = _process_row_with_sp(
                        row,
                        messages_col=msg_col,
                        topic_col=top_col,
                        sub_topic_col=sub_col,
                        sp=sp,
                        byte_ids=byte_ids,
                        context_lengths=context_lengths,
                        char_cache=char_cache,
                    )
                    _consume_result(res)
                progress.update(len(batch))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(resolved_tokenizer), context_lengths),
            ) as executor:
                payloads = (
                    (batch, msg_col, top_col, sub_col) for batch in _limited_batches()
                )
                for results in executor.map(_process_batch_worker, payloads, chunksize=1):
                    for res in results:
                        _consume_result(res)
                    progress.update(len(results))
    finally:
        progress.close()

    # Special tokens & roles report
    role_rows: dict[str, Any] = {}
    for role, msg_cnt in sorted(role_msg_totals.items(), key=lambda kv: (-kv[1], kv[0])):
        piece_id = sp.piece_to_id(f"<{role}>")
        role_rows[role] = {
            "messages": msg_cnt,
            "conversations": role_conv_totals[role],
            "expected_tag": f"<{role}>",
            "in_vocab_as_single_piece": piece_id != unk_id and piece_id >= 0,
            "piece_id": piece_id if piece_id != unk_id else None,
        }

    candidate_records: list[dict[str, Any]] = []
    for (category, tok), stats in sorted(
        candidate_totals.items(),
        key=lambda kv: (-kv[1]["occurrences"], kv[0][0], kv[0][1]),
    ):
        pid = sp.piece_to_id(tok)
        in_vocab = pid != unk_id and pid >= 0
        candidate_records.append(
            {
                "token": tok,
                "category": category,
                "in_vocab_as_single_piece": in_vocab,
                "piece_id": pid if in_vocab else None,
                "encoded_pieces": sp.encode_as_pieces(tok),
                "occurrences": stats["occurrences"],
                "affected_conversations": stats["conversations"],
                "snippets": stats["snippets"],
            }
        )

    _write_csv(
        resolved_output / "candidate_special_tokens.csv",
        [
            "token",
            "category",
            "in_vocab_as_single_piece",
            "piece_id",
            "encoded_pieces",
            "occurrences",
            "affected_conversations",
            "sample_snippet",
        ],
        [
            [
                rec["token"],
                rec["category"],
                rec["in_vocab_as_single_piece"],
                rec["piece_id"] if rec["piece_id"] is not None else "",
                " ".join(rec["encoded_pieces"]),
                rec["occurrences"],
                rec["affected_conversations"],
                rec["snippets"][0] if rec["snippets"] else "",
            ]
            for rec in candidate_records
        ],
    )

    byte_char_rows: list[dict[str, Any]] = []
    for ch, occ in byte_char_occ.most_common(100):
        byte_char_rows.append(
            {
                "char": ch,
                "codepoint": f"U+{ord(ch):04X}",
                "unicode_name": unicodedata.name(ch, "UNKNOWN"),
                "occurrences": occ,
                "conversations": byte_char_convs[ch],
                "encoded_pieces": sp.encode_as_pieces(ch),
            }
        )
    _write_csv(
        resolved_output / "byte_fallback_chars.csv",
        ["char", "codepoint", "unicode_name", "occurrences", "conversations", "encoded_pieces"],
        [
            [
                r["char"],
                r["codepoint"],
                r["unicode_name"],
                r["occurrences"],
                r["conversations"],
                " ".join(r["encoded_pieces"]),
            ]
            for r in byte_char_rows
        ],
    )

    special_report = {
        "scope": "all_scanned_rows",
        "tokenizer": {
            "path": str(resolved_tokenizer),
            "vocab_size": sp.vocab_size(),
            "unk_id": unk_id,
            "bos_id": sp.bos_id(),
            "eos_id": sp.eos_id(),
            "pad_id": sp.pad_id(),
        },
        "roles": role_rows,
        "structural_validation_errors": dict(struct_error_counts),
        "normalization_errors": dict(norm_errors),
        "unk_tokens": total_unk_tokens,
        "unk_conversations": unk_convs,
        "byte_fallback_tokens": total_byte_tokens,
        "byte_fallback_pct_of_content_tokens": _safe_pct(total_byte_tokens, total_content_tokens),
        "byte_fallback_conversations": byte_convs,
        "total_content_tokens": total_content_tokens,
        "replacement_chars": total_replacement_chars,
        "replacement_char_conversations": replacement_convs,
        "control_chars": total_control_chars,
        "control_char_conversations": control_convs,
        "candidate_special_tokens": candidate_records,
        "top_byte_fallback_chars": byte_char_rows,
    }
    _write_json(resolved_output / "special_tokens_report.json", special_report)

    # Topics and sub-topics CSVs
    topic_csv_rows: list[list[Any]] = []
    for topic, agg in sorted(
        topic_aggs.items(), key=lambda kv: (-kv[1]["conversations"], kv[0])
    ):
        fs = compute_distribution_stats(agg["full_tokens"])
        fts = compute_distribution_stats(agg["first_turn_tokens"])
        topic_csv_rows.append(
            [
                topic,
                agg["conversations"],
                agg["valid_sft_conversations"],
                agg["excluded"],
                agg["suspect"],
                round(agg["turns_sum"] / agg["conversations"], 2),
                fs["p50"],
                fs["p95"],
                fs["max"],
                fs["mean"],
                fts["p50"],
                fts["p95"],
                fts["max"],
            ]
        )
    _write_csv(
        resolved_output / "topics.csv",
        [
            "topic",
            "conversations",
            "valid_sft_conversations",
            "excluded",
            "suspect_category",
            "mean_turns",
            "full_p50_tokens",
            "full_p95_tokens",
            "full_max_tokens",
            "full_mean_tokens",
            "first_turn_p50_tokens",
            "first_turn_p95_tokens",
            "first_turn_max_tokens",
        ],
        topic_csv_rows,
    )

    sub_csv_rows: list[list[Any]] = []
    for (t_key, sub_topic), agg in sorted(
        sub_topic_aggs.items(), key=lambda kv: (-kv[1]["conversations"], kv[0])
    ):
        fs = compute_distribution_stats(agg["full_tokens"])
        fts = compute_distribution_stats(agg["first_turn_tokens"])
        sub_csv_rows.append(
            [
                t_key,
                sub_topic,
                agg["conversations"],
                agg["valid_sft_conversations"],
                agg["excluded"],
                agg["suspect"],
                round(agg["turns_sum"] / agg["conversations"], 2),
                fs["p50"],
                fs["p95"],
                fs["max"],
                fts["p50"],
                fts["p95"],
                fts["max"],
            ]
        )
    _write_csv(
        resolved_output / "sub_topics.csv",
        [
            "topic",
            "sub_topic",
            "conversations",
            "valid_sft_conversations",
            "excluded",
            "suspect_category",
            "mean_turns",
            "full_p50_tokens",
            "full_p95_tokens",
            "full_max_tokens",
            "first_turn_p50_tokens",
            "first_turn_p95_tokens",
            "first_turn_max_tokens",
        ],
        sub_csv_rows,
    )

    _write_json(
        resolved_output / "category_samples.json",
        {
            "samples_per_topic": dict(sorted(topic_samples.items())),
            "suspect_sub_topics": dict(sorted(suspect_sub_samples.items())),
        },
    )

    # Context-fit summary CSV (on kept rows)
    n_kept = len(kept_full_tokens)
    total_full_tokens_kept = sum(kept_full_tokens)
    total_full_asst_kept = sum(kept_full_asst)
    context_fit_rows: list[list[Any]] = []
    context_fit_dict: dict[str, dict[str, Any]] = {}

    for ctx in context_lengths:
        full_fit = sum(1 for v in kept_full_tokens if v <= ctx)
        first_fit = sum(1 for v in kept_first_tokens if v <= ctx)
        maxfit_conv = sum(1 for mf in kept_max_fit if mf[ctx][0] >= 1)

        full_fit_asst = sum(
            a
            for v, a in zip(kept_full_tokens, kept_full_asst, strict=True)
            if v <= ctx
        )
        first_fit_asst = sum(
            a
            for v, a in zip(kept_first_tokens, kept_first_asst, strict=True)
            if v <= ctx
        )
        maxfit_asst = sum(mf[ctx][2] for mf in kept_max_fit)

        full_fit_tok = sum(v for v in kept_full_tokens if v <= ctx)
        first_fit_tok = sum(v for v in kept_first_tokens if v <= ctx)
        maxfit_tok = sum(mf[ctx][1] for mf in kept_max_fit)
        avg_kept_turns = (
            round(sum(mf[ctx][0] for mf in kept_max_fit) / n_kept, 3) if n_kept else 0.0
        )

        row_info = {
            "context_length": ctx,
            "kept_conversations": n_kept,
            "full_fit_conversations": full_fit,
            "full_fit_pct": _safe_pct(full_fit, n_kept),
            "first_turn_fit_conversations": first_fit,
            "first_turn_fit_pct": _safe_pct(first_fit, n_kept),
            "max_fitting_turns_conversations": maxfit_conv,
            "max_fitting_turns_pct": _safe_pct(maxfit_conv, n_kept),
            "full_fit_tokens_pct": _safe_pct(full_fit_tok, total_full_tokens_kept),
            "first_turn_fit_tokens_pct": _safe_pct(first_fit_tok, total_full_tokens_kept),
            "max_fitting_turns_tokens_pct": _safe_pct(maxfit_tok, total_full_tokens_kept),
            "full_fit_assistant_targets_pct": _safe_pct(full_fit_asst, total_full_asst_kept),
            "first_turn_fit_assistant_targets_pct": _safe_pct(
                first_fit_asst, total_full_asst_kept
            ),
            "max_fitting_turns_assistant_targets_pct": _safe_pct(
                maxfit_asst, total_full_asst_kept
            ),
            "mean_fitting_turns": avg_kept_turns,
        }
        context_fit_dict[str(ctx)] = row_info
        context_fit_rows.append(
            [
                ctx,
                n_kept,
                full_fit,
                row_info["full_fit_pct"],
                first_fit,
                row_info["first_turn_fit_pct"],
                maxfit_conv,
                row_info["max_fitting_turns_pct"],
                row_info["full_fit_assistant_targets_pct"],
                row_info["first_turn_fit_assistant_targets_pct"],
                row_info["max_fitting_turns_assistant_targets_pct"],
                avg_kept_turns,
            ]
        )

    _write_csv(
        resolved_output / "context_fit_summary.csv",
        [
            "context_length",
            "kept_conversations",
            "full_fit_conversations",
            "full_fit_pct",
            "first_turn_fit_conversations",
            "first_turn_fit_pct",
            "max_fitting_turns_conversations",
            "max_fitting_turns_pct",
            "full_fit_assistant_targets_pct",
            "first_turn_fit_assistant_targets_pct",
            "max_fitting_turns_assistant_targets_pct",
            "mean_fitting_turns",
        ],
        context_fit_rows,
    )

    # Turn distribution CSV
    turn_rows: list[list[Any]] = []
    for t_count, lengths in sorted(kept_turn_buckets.items()):
        stats = compute_distribution_stats(lengths)
        turn_rows.append(
            [
                t_count,
                len(lengths),
                _safe_pct(len(lengths), n_kept),
                stats["min"],
                stats["p50"],
                stats["p95"],
                stats["max"],
                stats["mean"],
            ]
        )
    _write_csv(
        resolved_output / "turn_distribution.csv",
        ["assistant_turns", "conversations", "pct", "min_tokens", "p50_tokens", "p95_tokens", "max_tokens", "mean_tokens"],
        turn_rows,
    )

    plots_written = _make_plots(
        resolved_output,
        full_tokens=kept_full_tokens,
        first_turn_tokens=kept_first_tokens,
        full_assistant_tokens=kept_full_asst,
        first_turn_assistant_tokens=kept_first_asst,
        turn_counts=kept_turn_counts,
        max_fit_rows=kept_max_fit,
        context_lengths=context_lengths,
        topic_kept_records=kept_topic_lengths,
    )

    suspect_topics_list = sorted(
        k for k, v in topic_aggs.items() if v["suspect"]
    )
    suspect_sub_list = sorted(
        f"{k[0]} / {k[1]}" for k, v in sub_topic_aggs.items() if v["suspect"]
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(resolved_input),
        "output_dir": str(resolved_output),
        "data_files": [p.name for p in data_files],
        "schema": schema,
        "columns": {
            "messages": msg_col,
            "topic": top_col,
            "sub_topic": sub_col,
        },
        "filters": {
            "suspect_pattern": suspect_pattern,
            "exclude_topics": sorted(exclude_topic_set),
            "exclude_sub_topics": sorted(exclude_sub_set),
            "exclude_patterns": list(exclude_patterns),
        },
        "counts": {
            "total_rows": total_rows,
            "normalized_rows": total_rows - sum(norm_errors.values()),
            "normalization_errors": dict(norm_errors),
            "valid_sft_rows": valid_sft_rows,
            "excluded_rows": excluded_rows,
            "kept_rows": kept_rows,
            "distinct_topics": len(topic_aggs),
            "distinct_sub_topics": len(sub_topic_aggs),
            "suspect_topics": suspect_topics_list,
            "suspect_sub_topics_count": len(suspect_sub_list),
        },
        "special_tokens_summary": {
            "roles": role_rows,
            "candidate_special_token_count": len(candidate_records),
            "unk_tokens": total_unk_tokens,
            "byte_fallback_tokens": total_byte_tokens,
            "byte_fallback_pct_of_content_tokens": _safe_pct(
                total_byte_tokens, total_content_tokens
            ),
            "replacement_chars": total_replacement_chars,
            "control_chars": total_control_chars,
        },
        "kept_distributions": {
            "full_tokens": compute_distribution_stats(kept_full_tokens),
            "first_turn_tokens": compute_distribution_stats(kept_first_tokens),
            "full_assistant_tokens": compute_distribution_stats(kept_full_asst),
            "first_turn_assistant_tokens": compute_distribution_stats(kept_first_asst),
            "turn_count": compute_distribution_stats(kept_turn_counts),
        },
        "context_fit": context_fit_dict,
        "plots": plots_written,
    }
    _write_json(resolved_output / "summary.json", summary)

    # Concise human-readable terminal summary
    print(f"\n=== SFT Dataset Study: {resolved_input.name} ===")
    print(
        f"Rows: total={total_rows:,}, valid_sft={valid_sft_rows:,}, "
        f"excluded={excluded_rows:,}, kept={kept_rows:,}"
    )
    print(
        "Roles: "
        + ", ".join(
            f"{r}={info['messages']:,}(in_vocab={info['in_vocab_as_single_piece']})"
            for r, info in role_rows.items()
        )
    )
    print(
        f"Special token candidates={len(candidate_records)}, unk={total_unk_tokens:,}, "
        f"byte_fallback={total_byte_tokens:,} ({_safe_pct(total_byte_tokens, total_content_tokens):.3f}%), "
        f"replacement_char={total_replacement_chars:,}"
    )
    if candidate_records:
        top_cands = ", ".join(
            f"{c['token']}({c['occurrences']:,})" for c in candidate_records[:6]
        )
        print(f"Top special-token candidates: {top_cands}")
    if topic_aggs:
        print(
            f"Topics: {len(topic_aggs)} distinct, {len(sub_topic_aggs)} sub-topics; "
            f"suspect topics={suspect_topics_list[:8]}"
        )
    print("Context fit (kept rows: full% / first_turn% / max_fit_asst_tokens%):")
    for ctx in context_lengths:
        info = context_fit_dict[str(ctx)]
        print(
            f"  ctx={ctx:<5} full={info['full_fit_pct']:6.2f}%  "
            f"first_turn={info['first_turn_fit_pct']:6.2f}%  "
            f"max_fit_asst={info['max_fitting_turns_assistant_targets_pct']:6.2f}%  "
            f"(mean_turns={info['mean_fitting_turns']:.2f})"
        )
    print(f"Reports and plots written to: {resolved_output}\n")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit an SFT dataset for special tokens/roles, inspect & filter categories, "
            "and plot multiturn vs first-turn token length distributions."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to an SFT dataset directory or file (.parquet, .jsonl, .jsonl.gz, .json)",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER,
        help=f"SentencePiece tokenizer.model path (default: {DEFAULT_TOKENIZER})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Output report directory (default: {DEFAULT_OUTPUT_ROOT}/<input_name>)",
    )
    parser.add_argument(
        "--messages-column",
        default=None,
        help="Override auto-detected messages column name",
    )
    parser.add_argument(
        "--topic-column",
        default=None,
        help="Override auto-detected topic column (pass '' to disable)",
    )
    parser.add_argument(
        "--sub-topic-column",
        default=None,
        help="Override auto-detected sub-topic column (pass '' to disable)",
    )
    parser.add_argument(
        "--context-lengths",
        default="512,1024,2048,4096",
        help="Comma-separated context lengths to evaluate (default: 512,1024,2048,4096)",
    )
    parser.add_argument(
        "--suspect-pattern",
        default=DEFAULT_SUSPECT_PATTERN,
        help="Case-insensitive regex flagging suspect categories (e.g. translations)",
    )
    parser.add_argument(
        "--exclude-topic",
        action="append",
        default=[],
        help="Repeatable case-insensitive exact topic name to exclude from length distributions",
    )
    parser.add_argument(
        "--exclude-sub-topic",
        action="append",
        default=[],
        help="Repeatable case-insensitive exact sub-topic name to exclude",
    )
    parser.add_argument(
        "--exclude-pattern",
        action="append",
        default=[],
        help="Repeatable case-insensitive regex to exclude matching topics/sub-topics",
    )
    parser.add_argument(
        "--samples-per-topic",
        type=int,
        default=2,
        help="Number of truncated conversation previews saved per topic (default: 2)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Worker processes for parallel tokenization (default: 4)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Rows per processing batch (default: 512)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on rows to process (for quick tests)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files in --output-dir",
    )

    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.samples_per_topic < 0:
        parser.error("--samples-per-topic must be >= 0")
    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be >= 1")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    study_sft_dataset(
        input_path=args.input,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        messages_column=args.messages_column,
        topic_column=args.topic_column,
        sub_topic_column=args.sub_topic_column,
        context_lengths=_parse_context_lengths(args.context_lengths),
        suspect_pattern=args.suspect_pattern,
        exclude_topics=args.exclude_topic,
        exclude_sub_topics=args.exclude_sub_topic,
        exclude_patterns=args.exclude_pattern,
        samples_per_topic=args.samples_per_topic,
        workers=args.workers,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
