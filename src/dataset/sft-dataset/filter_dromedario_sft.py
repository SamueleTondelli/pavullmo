"""Filter, deduplicate, and split sapienzanlp/dromedario-3-sft-dataset for Italian SFT."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import pyarrow.parquet as pq
from tqdm import tqdm

_SFT_DIR = str(Path(__file__).resolve().parent)
if _SFT_DIR not in sys.path:
    sys.path.insert(0, _SFT_DIR)

import sft_content_filters  # noqa: E402
import study_sft_dataset  # noqa: E402


DEFAULT_INPUT_DIR = Path("~/sft-datasets/dromedario-3-it")
DEFAULT_OUTPUT_DIR = Path("~/sft-datasets/dromedario-3-it-filtered")
DEFAULT_MESSAGES_SOURCE = "auto"
DEFAULT_DROP_SYSTEM_PROB = 0.25
DEFAULT_VAL_FRACTION = 0.01
DEFAULT_TEST_FRACTION = 0.01
DEFAULT_SEED = 42
DEFAULT_AUDIT_SAMPLES_PER_REASON = 15
SPLITS = ("train", "validation", "test")

DEFAULT_EXCLUDED_SOURCE_PATTERNS: tuple[str, ...] = (
    r"gsm8k",
    r"\bmath\b",
    r"numina",
    r"algebra",
    r"geometry",
    r"calculus",
    r"orca_math",
    r"cot_math",
    r"\bcode\b",
    r"coding",
    r"programming",
    r"starcoder",
    r"evol_code",
    r"python",
    r"\bsql\b",
    r"mbpp",
    r"humaneval",
    r"leetcode",
    r"github",
)

DEFAULT_EXCLUDED_TASK_PATTERNS: tuple[str, ...] = (
    r"\bcode\b",
    r"coding",
    r"programming",
    r"program\s+execution",
    r"program\s+synthesis",
    r"software",
    r"debug",
    r"algorithm",
    r"\bsql\b",
    r"regex",
    r"\bmath",
    r"arithmetic",
    r"algebra",
    r"geometry",
    r"calculus",
    r"equation",
    r"numerical",
    r"quantitative",
    r"statistics",
    r"probability",
    r"theorem",
    r"number\s+theory",
    r"word\s+problem",
    r"symbolic\s+reasoning",
    r"logical\s+reasoning",
    r"computation",
)

DEFAULT_EXCLUDED_DOMAIN_PATTERNS: tuple[str, ...] = (
    r"\bmath",
    r"statistics",
    r"probability",
    r"algebra",
    r"geometry",
    r"calculus",
    r"arithmetic",
    r"computer\s+science",
    r"programming",
    r"\bcode\b",
    r"coding",
    r"software",
    r"information\s+technology",
    r"web\s+development",
    r"database",
    r"cybersecurity",
    r"computer\s+security",
    r"networking",
    r"operating\s+system",
    r"electrical\s+engineering",
    r"physics",
    r"engineering",
    r"machine\s+learning",
    r"data\s+science",
    r"artificial\s+intelligence",
)


def _hash_fraction(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _has_nonempty_flags(raw_flags: Any) -> bool:
    if raw_flags is None:
        return False
    if hasattr(raw_flags, "as_py"):
        raw_flags = raw_flags.as_py()
    if isinstance(raw_flags, (list, tuple, set)):
        return any(str(item).strip() for item in raw_flags if item is not None)
    if isinstance(raw_flags, str):
        stripped = raw_flags.strip()
        return bool(stripped and stripped != "[]")
    return bool(raw_flags)


def _select_raw_messages(
    row: dict[str, Any],
    *,
    messages_source: str,
    messages_column: str | None,
) -> tuple[Any, str | None]:
    if messages_column is not None:
        return row.get(messages_column), messages_column

    has_orig = "messages_orig" in row
    has_transl = "messages_transl" in row
    if not has_orig and not has_transl:
        if "messages" in row:
            return row.get("messages"), "messages"
        return row.get("conversations"), "conversations"

    if messages_source == "orig":
        return row.get("messages_orig"), "messages_orig"
    if messages_source == "transl":
        return row.get("messages_transl"), "messages_transl"

    lang_orig = str(row.get("lang_orig") or "").strip().casefold()
    if lang_orig == "it":
        orig = row.get("messages_orig")
        if orig is not None:
            return orig, "messages_orig"
        return row.get("messages_transl"), "messages_transl"
    return row.get("messages_transl"), "messages_transl"


def _has_foreign_special_token(text: str) -> bool:
    return any(pat.search(text) for pat in study_sft_dataset.FOREIGN_SPECIAL_PATTERNS)


def _preview_messages(messages: Sequence[dict[str, str]], max_chars: int = 240) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for msg in messages[:4]:
        content = " ".join(msg["content"].split())
        if len(content) > max_chars:
            content = content[: max_chars - 3] + "..."
        out.append({"role": msg["role"], "content": content})
    return out


_WORKER_CFG: dict[str, Any] = {}


def _compile_patterns(patterns: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns if p.strip())


def _init_worker(cfg: dict[str, Any]) -> None:
    global _WORKER_CFG
    _WORKER_CFG = {
        **cfg,
        "source_res": _compile_patterns(cfg["exclude_source_patterns"]),
        "task_res": _compile_patterns(cfg["exclude_task_patterns"]),
        "domain_res": _compile_patterns(cfg["exclude_domain_patterns"]),
        "lang_filter": {s.strip().casefold() for s in cfg["lang_orig_filter"] if s.strip()},
    }


def _evaluate_row(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    lang_raw = row.get("lang_orig")
    lang_str = str(lang_raw).strip() if lang_raw is not None else None
    source_raw = row.get("source")
    source_str = str(source_raw).strip() if source_raw is not None else None
    task_raw = row.get("task")
    task_str = str(task_raw).strip() if task_raw is not None else None
    domain_raw = row.get("domain")
    domain_str = str(domain_raw).strip() if domain_raw is not None else None

    lang_filter: set[str] = cfg["lang_filter"]
    if lang_filter:
        if lang_str is None or lang_str.casefold() not in lang_filter:
            return {"status": "rejected", "reason": "excluded_by_lang_orig", "detail": lang_str or "(missing)"}

    if cfg["drop_flagged"] and _has_nonempty_flags(row.get("flags")):
        return {"status": "rejected", "reason": "dropped_flagged"}

    raw_messages, used_col = _select_raw_messages(
        row,
        messages_source=cfg["messages_source"],
        messages_column=cfg["messages_column"],
    )
    if raw_messages is None:
        return {"status": "rejected", "reason": "missing_italian_messages"}

    if source_str and any(pat.search(source_str) for pat in cfg["source_res"]):
        return {"status": "rejected", "reason": "excluded_by_source", "detail": source_str}
    if task_str and any(pat.search(task_str) for pat in cfg["task_res"]):
        return {"status": "rejected", "reason": "excluded_by_task", "detail": task_str}
    if domain_str and any(pat.search(domain_str) for pat in cfg["domain_res"]):
        return {"status": "rejected", "reason": "excluded_by_domain", "detail": domain_str}

    messages, norm_err = study_sft_dataset.normalize_messages(raw_messages)
    if messages is None:
        return {"status": "rejected", "reason": "invalid_structure", "detail": norm_err or "normalize_failed"}

    empty_sys_stripped = False
    if messages and messages[0]["role"] == "system" and not messages[0]["content"].strip():
        messages = messages[1:]
        empty_sys_stripped = True

    struct_errors, is_valid_sft = study_sft_dataset._audit_structure(messages)
    if not is_valid_sft:
        return {
            "status": "rejected",
            "reason": "invalid_structure",
            "detail": ",".join(struct_errors) or "audit_failed",
            "preview": _preview_messages(messages),
        }

    if not cfg["keep_special_tag_collisions"]:
        if any(study_sft_dataset.RESERVED_TAG_RE.search(m["content"]) for m in messages):
            return {
                "status": "rejected",
                "reason": "dropped_reserved_tag_collisions",
                "preview": _preview_messages(messages),
            }
        if any(_has_foreign_special_token(m["content"]) for m in messages):
            return {
                "status": "rejected",
                "reason": "dropped_foreign_special_tokens",
                "preview": _preview_messages(messages),
            }
        if any("\ufffd" in m["content"] for m in messages):
            return {
                "status": "rejected",
                "reason": "dropped_replacement_chars",
                "preview": _preview_messages(messages),
            }

    cleaned_messages = [
        {"role": m["role"], "content": m["content"].strip()}
        for m in messages
    ]

    content_res: sft_content_filters.ContentFilterResult | None = None
    if cfg["use_content_filter"]:
        content_res = sft_content_filters.classify_conversation(
            cleaned_messages, cfg["content_filter_config"]
        )
        if content_res.rejected:
            return {
                "status": "rejected",
                "reason": f"excluded_by_content_{content_res.category}",
                "content_category": content_res.category,
                "code_score": content_res.code_score,
                "math_score": content_res.math_score,
                "stem_score": content_res.stem_score,
                "content_reasons": list(content_res.reasons),
                "preview": _preview_messages(cleaned_messages),
            }

    canonical = json.dumps(cleaned_messages, ensure_ascii=False, separators=(",", ":"))
    content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "status": "ok",
        "content_hash": content_hash,
        "messages": cleaned_messages,
        "empty_sys_stripped": empty_sys_stripped,
        "used_col": used_col,
        "source": source_str,
        "task": task_str,
        "domain": domain_str,
        "lang_orig": lang_str,
        "code_score": content_res.code_score if content_res else 0.0,
        "math_score": content_res.math_score if content_res else 0.0,
        "stem_score": content_res.stem_score if content_res else 0.0,
        "content_reasons": list(content_res.reasons) if content_res else [],
    }


def _evaluate_batch_worker(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_evaluate_row(row, _WORKER_CFG) for row in batch]


def filter_dromedario_sft(
    *,
    input_path: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    messages_source: str = DEFAULT_MESSAGES_SOURCE,
    messages_column: str | None = None,
    lang_orig_filter: Sequence[str] = (),
    drop_flagged: bool = True,
    exclude_source_patterns: Sequence[str] = DEFAULT_EXCLUDED_SOURCE_PATTERNS,
    exclude_task_patterns: Sequence[str] = DEFAULT_EXCLUDED_TASK_PATTERNS,
    exclude_domain_patterns: Sequence[str] = DEFAULT_EXCLUDED_DOMAIN_PATTERNS,
    use_content_filter: bool = True,
    content_filter_config: sft_content_filters.ContentFilterConfig = sft_content_filters.ContentFilterConfig(),
    drop_system_prob: float = DEFAULT_DROP_SYSTEM_PROB,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    keep_special_tag_collisions: bool = False,
    workers: int = 1,
    batch_size: int = 1024,
    max_rows: int | None = None,
    audit_samples_per_reason: int = DEFAULT_AUDIT_SAMPLES_PER_REASON,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Filter Dromedario-3 SFT data, deduplicate, and write train/validation/test JSONL splits."""
    if messages_source not in ("auto", "orig", "transl"):
        raise ValueError(f"Unsupported --messages-source: {messages_source!r}")
    if not 0.0 <= drop_system_prob <= 1.0:
        raise ValueError(f"--drop-system-prob must be in [0, 1], got {drop_system_prob}")
    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ValueError("split fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1.0")
    if workers < 1:
        raise ValueError("--workers must be >= 1")
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if max_rows is not None and max_rows < 1:
        raise ValueError("--max-rows must be >= 1")

    resolved_input = input_path.expanduser().resolve()
    resolved_output = output_dir.expanduser().resolve()
    if resolved_output.exists() and any(resolved_output.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{resolved_output} is not empty; pass --overwrite to replace its files"
        )
    resolved_output.mkdir(parents=True, exist_ok=True)

    data_files = study_sft_dataset.discover_data_files(resolved_input)
    schema, first_rows = study_sft_dataset._inspect_schema_and_rows(data_files[0])
    est_rows: int | None = None
    if all(f.name.lower().endswith(".parquet") for f in data_files):
        est_rows = sum(
            int(pq.ParquetFile(f).metadata.num_rows)
            for f in data_files
            if pq.ParquetFile(f).metadata is not None
        )
    elif first_rows is not None and len(data_files) == 1:
        est_rows = first_rows

    if messages_column is not None:
        if schema and messages_column not in schema:
            raise ValueError(
                f"messages column {messages_column!r} not found in schema {list(schema.keys())}"
            )
    elif not any(
        c in schema for c in ("messages_orig", "messages_transl", "messages", "conversations")
    ):
        raise ValueError(
            f"Could not find Dromedario/SFT messages columns in {list(schema.keys())}; pass --messages-column"
        )

    candidate_cols = [
        col
        for col in (
            messages_column,
            "messages_orig",
            "messages_transl",
            "messages",
            "conversations",
            "source",
            "task",
            "domain",
            "lang_orig",
            "flags",
        )
        if col is not None and col in schema
    ]
    select_cols = list(dict.fromkeys(candidate_cols))

    worker_cfg: dict[str, Any] = {
        "messages_source": messages_source,
        "messages_column": messages_column,
        "lang_orig_filter": list(lang_orig_filter),
        "drop_flagged": drop_flagged,
        "exclude_source_patterns": list(exclude_source_patterns),
        "exclude_task_patterns": list(exclude_task_patterns),
        "exclude_domain_patterns": list(exclude_domain_patterns),
        "use_content_filter": use_content_filter,
        "content_filter_config": content_filter_config,
        "keep_special_tag_collisions": keep_special_tag_collisions,
    }

    counts: Counter[str] = Counter()
    excluded_sources: Counter[str] = Counter()
    excluded_tasks: Counter[str] = Counter()
    excluded_domains: Counter[str] = Counter()
    invalid_structure_breakdown: Counter[str] = Counter()
    kept_sources: Counter[str] = Counter()
    kept_lang_orig: Counter[str] = Counter()
    used_message_columns: Counter[str] = Counter()
    rule_hits: Counter[str] = Counter()
    audit_rejected: dict[str, list[dict[str, Any]]] = {}
    audit_borderline: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    split_stats: dict[str, dict[str, Any]] = {
        name: {"examples": 0, "system_prompts_dropped": 0, "hasher": hashlib.sha256()}
        for name in SPLITS
    }
    tmp_paths: dict[str, Path] = {}
    handles: dict[str, Any] = {}

    total_target = min(est_rows, max_rows) if (est_rows and max_rows) else (max_rows or est_rows)
    progress = tqdm(total=total_target, desc="Filtering Dromedario-3 SFT", unit="rows")

    def _consume_batch(results: list[dict[str, Any]]) -> None:
        for res in results:
            counts["total_scanned"] += 1
            if res["status"] == "rejected":
                reason = res["reason"]
                counts[reason] += 1
                if reason == "excluded_by_source" and res.get("detail"):
                    excluded_sources[res["detail"]] += 1
                elif reason == "excluded_by_task" and res.get("detail"):
                    excluded_tasks[res["detail"]] += 1
                elif reason == "excluded_by_domain" and res.get("detail"):
                    excluded_domains[res["detail"]] += 1
                elif reason == "invalid_structure" and res.get("detail"):
                    invalid_structure_breakdown[res["detail"]] += 1
                for r in res.get("content_reasons", ()):
                    rule_hits[r] += 1
                if audit_samples_per_reason > 0 and "preview" in res:
                    bucket = audit_rejected.setdefault(reason, [])
                    if len(bucket) < audit_samples_per_reason:
                        bucket.append(
                            {
                                "detail": res.get("detail"),
                                "code_score": res.get("code_score"),
                                "math_score": res.get("math_score"),
                                "stem_score": res.get("stem_score"),
                                "reasons": res.get("content_reasons", []),
                                "preview": res["preview"],
                            }
                        )
                continue

            content_hash = res["content_hash"]
            if content_hash in seen_hashes:
                counts["duplicates_removed"] += 1
                continue
            seen_hashes.add(content_hash)

            if res["empty_sys_stripped"]:
                counts["empty_system_prompts_stripped"] += 1

            for r in res.get("content_reasons", ()):
                rule_hits[r] += 1
            max_score = max(res["code_score"], res["math_score"], res["stem_score"])
            if (
                audit_samples_per_reason > 0
                and max_score > 0.0
                and len(audit_borderline) < audit_samples_per_reason * 2
            ):
                audit_borderline.append(
                    {
                        "code_score": res["code_score"],
                        "math_score": res["math_score"],
                        "stem_score": res["stem_score"],
                        "reasons": res["content_reasons"],
                        "preview": _preview_messages(res["messages"]),
                    }
                )

            split_val = _hash_fraction(f"{seed}:split:{content_hash}")
            if split_val < test_fraction:
                split_name = "test"
            elif split_val < test_fraction + val_fraction:
                split_name = "validation"
            else:
                split_name = "train"

            cleaned_messages = res["messages"]
            dropped_system = False
            final_messages = cleaned_messages
            if cleaned_messages[0]["role"] == "system":
                counts["rows_with_system_prompt"] += 1
                if _hash_fraction(f"{seed}:drop_system:{content_hash}") < drop_system_prob:
                    final_messages = cleaned_messages[1:]
                    dropped_system = True
                    counts["system_prompts_dropped"] += 1

            record: dict[str, Any] = {
                "id": f"dromedario3_{content_hash[:16]}",
                "messages": final_messages,
                "system_prompt_dropped": dropped_system,
                "source_dataset": "dromedario-3",
            }
            if res["source"]:
                record["source"] = res["source"]
                kept_sources[res["source"]] += 1
            if res["task"]:
                record["task"] = res["task"]
            if res["domain"]:
                record["domain"] = res["domain"]
            if res["lang_orig"]:
                record["lang_orig"] = res["lang_orig"]
                kept_lang_orig[res["lang_orig"]] += 1
            if res["used_col"]:
                used_message_columns[res["used_col"]] += 1

            line_bytes = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
            handles[split_name].write(line_bytes)
            split_stats[split_name]["hasher"].update(line_bytes)
            split_stats[split_name]["examples"] += 1
            if dropped_system:
                split_stats[split_name]["system_prompts_dropped"] += 1
            counts["kept"] += 1

    def _iter_limited_batches() -> Any:
        scanned = 0
        for batch in study_sft_dataset._iter_row_batches(data_files, select_cols, batch_size):
            if max_rows is not None:
                remaining = max_rows - scanned
                if remaining <= 0:
                    break
                if len(batch) > remaining:
                    batch = batch[:remaining]
            scanned += len(batch)
            yield batch

    try:
        for split_name in SPLITS:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{split_name}.jsonl.",
                suffix=".tmp",
                dir=str(resolved_output),
            )
            tmp_paths[split_name] = Path(tmp_name)
            handles[split_name] = os.fdopen(fd, "wb")

        if workers == 1:
            local_cfg = {
                **worker_cfg,
                "source_res": _compile_patterns(exclude_source_patterns),
                "task_res": _compile_patterns(exclude_task_patterns),
                "domain_res": _compile_patterns(exclude_domain_patterns),
                "lang_filter": {s.strip().casefold() for s in lang_orig_filter if s.strip()},
            }
            for batch in _iter_limited_batches():
                res_batch = [_evaluate_row(row, local_cfg) for row in batch]
                _consume_batch(res_batch)
                progress.update(len(batch))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(worker_cfg,),
            ) as executor:
                for res_batch in executor.map(_evaluate_batch_worker, _iter_limited_batches(), chunksize=1):
                    _consume_batch(res_batch)
                    progress.update(len(res_batch))

        for split_name, frac in (
            ("train", 1.0 - val_fraction - test_fraction),
            ("validation", val_fraction),
            ("test", test_fraction),
        ):
            if frac > 0.0 and split_stats[split_name]["examples"] == 0:
                _atomic_write_json(
                    resolved_output / "audit_samples.json",
                    {
                        "rejected_samples": audit_rejected,
                        "borderline_kept_samples": audit_borderline,
                    },
                )
                raise ValueError(
                    f"Split {split_name!r} received 0 examples (fraction={frac}); "
                    f"counts={dict(sorted(counts.items()))}; "
                    f"invalid_structure_breakdown={dict(invalid_structure_breakdown.most_common(10))}"
                )

        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()

        for split_name, tmp_path in tmp_paths.items():
            os.replace(tmp_path, resolved_output / f"{split_name}.jsonl")
        tmp_paths.clear()
    except BaseException:
        for handle in handles.values():
            try:
                handle.close()
            except OSError:
                pass
        for tmp_path in tmp_paths.values():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        progress.close()

    with_sys = counts["rows_with_system_prompt"]
    dropped_sys = counts["system_prompts_dropped"]
    actual_drop_rate = round(dropped_sys / with_sys, 6) if with_sys else 0.0

    metadata: dict[str, Any] = {
        "format_version": 2,
        "dataset": "dromedario-3",
        "split_strategy": "deterministic_hash_after_filter_and_dedup",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(resolved_input),
        "input_files": [p.name for p in data_files],
        "input_schema": schema,
        "messages_source": messages_source,
        "drop_flagged": drop_flagged,
        "use_content_filter": use_content_filter,
        "seed": seed,
        "validation_fraction": val_fraction,
        "test_fraction": test_fraction,
        "drop_system_prob": drop_system_prob,
        "actual_system_drop_fraction": actual_drop_rate,
        "counts": dict(sorted(counts.items())),
        "excluded_by_source_top": dict(excluded_sources.most_common(30)),
        "excluded_by_task_top": dict(excluded_tasks.most_common(30)),
        "excluded_by_domain_top": dict(excluded_domains.most_common(30)),
        "invalid_structure_breakdown": dict(invalid_structure_breakdown.most_common(20)),
        "kept_by_source_top": dict(kept_sources.most_common(30)),
        "kept_by_lang_orig": dict(kept_lang_orig),
        "used_message_columns": dict(used_message_columns),
        "content_rule_hits": dict(rule_hits.most_common(40)),
        "splits": {
            name: {
                "file": f"{name}.jsonl",
                "sha256": split_stats[name]["hasher"].hexdigest(),
                "examples": split_stats[name]["examples"],
                "system_prompts_dropped": split_stats[name]["system_prompts_dropped"],
            }
            for name in SPLITS
        },
    }
    _atomic_write_json(resolved_output / "metadata.json", metadata)
    _atomic_write_json(
        resolved_output / "audit_samples.json",
        {
            "rejected_samples": audit_rejected,
            "borderline_kept_samples": audit_borderline,
        },
    )

    print(f"\n=== Filtered Dromedario-3 SFT Dataset: {resolved_output} ===")
    print(
        f"Scanned: {counts['total_scanned']:,} | Kept: {counts['kept']:,} | "
        f"Flagged: {counts['dropped_flagged']:,} | Missing IT: {counts['missing_italian_messages']:,} | "
        f"Meta(src/task/dom): {counts['excluded_by_source']:,}/{counts['excluded_by_task']:,}/{counts['excluded_by_domain']:,} | "
        f"Content(code/math/stem/lang): "
        f"{counts['excluded_by_content_code']:,}/{counts['excluded_by_content_math']:,}/"
        f"{counts['excluded_by_content_stem_calc']:,}/{counts['excluded_by_content_non_italian']:,} | "
        f"Dups: {counts['duplicates_removed']:,}"
    )
    for name in SPLITS:
        info = metadata["splits"][name]
        print(
            f"  {name:<10} {info['examples']:>8,} examples "
            f"(system_dropped={info['system_prompts_dropped']:,}) -> {info['file']}"
        )
    print(f"Audit samples written to: {resolved_output / 'audit_samples.json'}\n")
    return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter math, programming, flagged, and non-Italian rows from Dromedario-3, "
            "deduplicate, and write train/validation/test JSONL splits for tokenize_sft.py."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Source Dromedario-3 dataset directory or file (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination splits directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--messages-source",
        choices=("auto", "orig", "transl"),
        default=DEFAULT_MESSAGES_SOURCE,
        help=(
            "Which messages column to extract: 'auto' uses messages_orig when lang_orig=it "
            "and messages_transl otherwise (default: auto)"
        ),
    )
    parser.add_argument(
        "--messages-column",
        default=None,
        help="Explicit single messages column override (bypasses --messages-source)",
    )
    parser.add_argument(
        "--lang-orig",
        action="append",
        default=[],
        help="Optional repeatable lang_orig value to keep (e.g. --lang-orig it)",
    )
    parser.add_argument(
        "--keep-flagged",
        action="store_true",
        help="Keep rows with non-empty Dromedario quality-control flags",
    )
    parser.add_argument(
        "--exclude-source-pattern",
        action="append",
        default=[],
        help="Additional case-insensitive regex to exclude by source column",
    )
    parser.add_argument(
        "--exclude-task-pattern",
        action="append",
        default=[],
        help="Additional case-insensitive regex to exclude by task column",
    )
    parser.add_argument(
        "--exclude-domain-pattern",
        action="append",
        default=[],
        help="Additional case-insensitive regex to exclude by domain column",
    )
    parser.add_argument(
        "--no-default-exclusions",
        action="store_true",
        help="Disable default math/coding metadata regex exclusions",
    )
    parser.add_argument(
        "--no-content-filter",
        action="store_true",
        help="Disable secondary text-based math/code/STEM/language classifier",
    )
    parser.add_argument(
        "--code-threshold",
        type=float,
        default=3.0,
        help="Code rejection score threshold (default: 3.0)",
    )
    parser.add_argument(
        "--math-threshold",
        type=float,
        default=3.0,
        help="Math rejection score threshold (default: 3.0)",
    )
    parser.add_argument(
        "--stem-threshold",
        type=float,
        default=3.5,
        help="Quantitative STEM calculation rejection score threshold (default: 3.5)",
    )
    parser.add_argument(
        "--keep-stem-calc",
        action="store_true",
        help="Do not filter quantitative physics/chemistry calculation problems",
    )
    parser.add_argument(
        "--no-language-filter",
        action="store_true",
        help="Disable non-Italian language sanity filtering",
    )
    parser.add_argument(
        "--drop-system-prob",
        type=float,
        default=DEFAULT_DROP_SYSTEM_PROB,
        help=f"Probability of dropping a leading system message (default: {DEFAULT_DROP_SYSTEM_PROB})",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=DEFAULT_VAL_FRACTION,
        help=f"Validation split fraction (default: {DEFAULT_VAL_FRACTION})",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=DEFAULT_TEST_FRACTION,
        help=f"Test split fraction (default: {DEFAULT_TEST_FRACTION})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic hash seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--keep-special-tag-collisions",
        action="store_true",
        help="Keep rows containing literal special chat tags or U+FFFD",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for row classification (default: 1)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Rows per input batch (default: 1024)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Process at most N input rows (useful for quick calibration)",
    )
    parser.add_argument(
        "--audit-samples-per-reason",
        type=int,
        default=DEFAULT_AUDIT_SAMPLES_PER_REASON,
        help=f"Sample conversations saved per rejection reason in audit_samples.json (default: {DEFAULT_AUDIT_SAMPLES_PER_REASON})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files in --output-dir",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    src_pats = (
        list(args.exclude_source_pattern)
        if args.no_default_exclusions
        else [*DEFAULT_EXCLUDED_SOURCE_PATTERNS, *args.exclude_source_pattern]
    )
    task_pats = (
        list(args.exclude_task_pattern)
        if args.no_default_exclusions
        else [*DEFAULT_EXCLUDED_TASK_PATTERNS, *args.exclude_task_pattern]
    )
    dom_pats = (
        list(args.exclude_domain_pattern)
        if args.no_default_exclusions
        else [*DEFAULT_EXCLUDED_DOMAIN_PATTERNS, *args.exclude_domain_pattern]
    )
    content_cfg = sft_content_filters.ContentFilterConfig(
        code_threshold=args.code_threshold,
        math_threshold=args.math_threshold,
        stem_calc_threshold=args.stem_threshold,
        filter_stem_calc=not args.keep_stem_calc,
        filter_non_italian=not args.no_language_filter,
    )
    filter_dromedario_sft(
        input_path=args.input,
        output_dir=args.output_dir,
        messages_source=args.messages_source,
        messages_column=args.messages_column,
        lang_orig_filter=args.lang_orig,
        drop_flagged=not args.keep_flagged,
        exclude_source_patterns=src_pats,
        exclude_task_patterns=task_pats,
        exclude_domain_patterns=dom_pats,
        use_content_filter=not args.no_content_filter,
        content_filter_config=content_cfg,
        drop_system_prob=args.drop_system_prob,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        keep_special_tag_collisions=args.keep_special_tag_collisions,
        workers=args.workers,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        audit_samples_per_reason=args.audit_samples_per_reason,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
