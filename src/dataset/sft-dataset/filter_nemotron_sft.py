"""Filter, clean, deduplicate, and split NVIDIA Nemotron-Post-Training-Dataset-v2 (multilingual_it)."""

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

from tqdm import tqdm

_SFT_DIR = str(Path(__file__).resolve().parent)
if _SFT_DIR not in sys.path:
    sys.path.insert(0, _SFT_DIR)

import sft_content_filters  # noqa: E402
import study_sft_dataset  # noqa: E402


DEFAULT_INPUT_DIR = Path("~/sft-datasets/nemotron-v2-it")
DEFAULT_OUTPUT_DIR = Path("~/sft-datasets/nemotron-v2-it-filtered")
DEFAULT_REASONING_MODE = "strip"
DEFAULT_DROP_SYSTEM_PROB = 0.25
DEFAULT_VAL_FRACTION = 0.01
DEFAULT_TEST_FRACTION = 0.01
DEFAULT_SEED = 42
DEFAULT_PROMPT_DEDUP_MIN_CHARS = 60
DEFAULT_AUDIT_SAMPLES_PER_REASON = 15
SPLITS = ("train", "validation", "test")

DEFAULT_EXCLUDED_CATEGORY_PATTERNS: tuple[str, ...] = (
    r"\bmath\b",
    r"\bcode\b",
    r"\bstem\b",
    r"\bscience\b",
    r"tool_calling",
    r"function_calling",
)

_NON_THINK_FOREIGN_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    pat for pat in study_sft_dataset.FOREIGN_SPECIAL_PATTERNS if "think" not in pat.pattern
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


def _has_foreign_special_token(text: str, *, allow_think_tags: bool = False) -> bool:
    patterns = (
        _NON_THINK_FOREIGN_PATTERNS
        if allow_think_tags
        else study_sft_dataset.FOREIGN_SPECIAL_PATTERNS
    )
    return any(pat.search(text) for pat in patterns)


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
        "category_res": _compile_patterns(cfg["exclude_category_patterns"]),
    }


def _evaluate_row(row: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    cat_raw = row.get("category")
    cat_str = str(cat_raw).strip() if cat_raw is not None else None
    if cat_str and any(pat.search(cat_str) for pat in cfg["category_res"]):
        return {"status": "rejected", "reason": "excluded_by_category", "detail": cat_str}

    reasoning_raw = row.get("reasoning")
    reasoning_str = str(reasoning_raw).strip() if reasoning_raw is not None else None
    generator_raw = row.get("generator")
    generator_str = str(generator_raw).strip() if generator_raw is not None else None

    reasoning_mode = cfg["reasoning_mode"]
    if reasoning_mode == "off-only" and reasoning_str is not None:
        if reasoning_str.casefold() != "off":
            return {"status": "rejected", "reason": "excluded_reasoning_on"}

    messages, norm_err = study_sft_dataset.normalize_messages(row.get(cfg["messages_col"]))
    if messages is None:
        return {"status": "rejected", "reason": "invalid_structure", "detail": norm_err or "normalize_failed"}

    empty_sys_stripped = False
    control_sys_stripped = False
    if messages and messages[0]["role"] == "system":
        raw_sys = messages[0]["content"]
        if not raw_sys.strip():
            messages = messages[1:]
            empty_sys_stripped = True
        else:
            cleaned_sys, modified = sft_content_filters.clean_nemotron_system_prompt(raw_sys)
            if modified:
                control_sys_stripped = True
                if not cleaned_sys:
                    messages = messages[1:]
                else:
                    messages = [{"role": "system", "content": cleaned_sys}, *messages[1:]]

    think_stripped = False
    processed_messages: list[dict[str, str]] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if reasoning_mode == "off-only" and sft_content_filters.has_think_markup(content):
            return {"status": "rejected", "reason": "excluded_reasoning_on"}
        if reasoning_mode == "strip" and role == "assistant":
            had_think = sft_content_filters.has_think_markup(content)
            cleaned, err = sft_content_filters.strip_think_blocks(content)
            if err is not None:
                return {
                    "status": "rejected",
                    "reason": err,
                    "preview": _preview_messages(messages),
                }
            if had_think:
                think_stripped = True
            content = cleaned
        processed_messages.append({"role": role, "content": content.strip()})

    struct_errors, is_valid_sft = study_sft_dataset._audit_structure(processed_messages)
    if not is_valid_sft:
        return {
            "status": "rejected",
            "reason": "invalid_structure",
            "detail": ",".join(struct_errors) or "audit_failed",
            "preview": _preview_messages(processed_messages),
        }

    if not cfg["keep_special_tag_collisions"]:
        if any(study_sft_dataset.RESERVED_TAG_RE.search(m["content"]) for m in processed_messages):
            return {
                "status": "rejected",
                "reason": "dropped_reserved_tag_collisions",
                "preview": _preview_messages(processed_messages),
            }
        allow_think = reasoning_mode == "keep"
        if any(_has_foreign_special_token(m["content"], allow_think_tags=allow_think) for m in processed_messages):
            return {
                "status": "rejected",
                "reason": "dropped_foreign_special_tokens",
                "preview": _preview_messages(processed_messages),
            }
        if any("\ufffd" in m["content"] for m in processed_messages):
            return {
                "status": "rejected",
                "reason": "dropped_replacement_chars",
                "preview": _preview_messages(processed_messages),
            }

    content_res: sft_content_filters.ContentFilterResult | None = None
    if cfg["use_content_filter"]:
        content_res = sft_content_filters.classify_conversation(
            processed_messages, cfg["content_filter_config"]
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
                "preview": _preview_messages(processed_messages),
            }

    canonical = json.dumps(processed_messages, ensure_ascii=False, separators=(",", ":"))
    content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    prompt_hash: str | None = None
    non_sys = [m for m in processed_messages if m["role"] != "system"]
    if (
        cfg["dedup_single_turn_prompts"]
        and len(non_sys) == 2
        and non_sys[0]["role"] == "user"
        and len(non_sys[0]["content"]) >= cfg["prompt_dedup_min_chars"]
    ):
        norm_prompt = " ".join(non_sys[0]["content"].split()).casefold()
        prompt_hash = hashlib.sha256(norm_prompt.encode("utf-8")).hexdigest()

    return {
        "status": "ok",
        "content_hash": content_hash,
        "prompt_hash": prompt_hash,
        "messages": processed_messages,
        "empty_sys_stripped": empty_sys_stripped,
        "control_sys_stripped": control_sys_stripped,
        "think_stripped": think_stripped,
        "category": cat_str,
        "reasoning": reasoning_str,
        "generator": generator_str,
        "code_score": content_res.code_score if content_res else 0.0,
        "math_score": content_res.math_score if content_res else 0.0,
        "stem_score": content_res.stem_score if content_res else 0.0,
        "content_reasons": list(content_res.reasons) if content_res else [],
    }


def _evaluate_batch_worker(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_evaluate_row(row, _WORKER_CFG) for row in batch]


def filter_nemotron_sft(
    *,
    input_path: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    reasoning_mode: str = DEFAULT_REASONING_MODE,
    messages_column: str | None = None,
    exclude_category_patterns: Sequence[str] = DEFAULT_EXCLUDED_CATEGORY_PATTERNS,
    use_content_filter: bool = True,
    content_filter_config: sft_content_filters.ContentFilterConfig = sft_content_filters.ContentFilterConfig(),
    dedup_single_turn_prompts: bool = True,
    prompt_dedup_min_chars: int = DEFAULT_PROMPT_DEDUP_MIN_CHARS,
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
    """Filter Nemotron-Post-Training-Dataset-v2 multilingual_it without requiring a topic column."""
    if reasoning_mode not in ("strip", "off-only", "keep"):
        raise ValueError(f"Unsupported --reasoning-mode: {reasoning_mode!r}")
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
    schema, msg_col, _, _, est_rows = study_sft_dataset.detect_columns(
        data_files,
        messages_column=messages_column,
    )
    select_cols = list(
        dict.fromkeys(
            col
            for col in (msg_col, "category", "reasoning", "generator")
            if col in schema
        )
    )

    worker_cfg: dict[str, Any] = {
        "messages_col": msg_col,
        "reasoning_mode": reasoning_mode,
        "exclude_category_patterns": list(exclude_category_patterns),
        "use_content_filter": use_content_filter,
        "content_filter_config": content_filter_config,
        "dedup_single_turn_prompts": dedup_single_turn_prompts,
        "prompt_dedup_min_chars": prompt_dedup_min_chars,
        "keep_special_tag_collisions": keep_special_tag_collisions,
    }

    counts: Counter[str] = Counter()
    excluded_categories: Counter[str] = Counter()
    invalid_structure_breakdown: Counter[str] = Counter()
    kept_generators: Counter[str] = Counter()
    kept_reasoning: Counter[str] = Counter()
    rule_hits: Counter[str] = Counter()
    audit_rejected: dict[str, list[dict[str, Any]]] = {}
    audit_borderline: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seen_prompt_hashes: set[str] = set()

    split_stats: dict[str, dict[str, Any]] = {
        name: {"examples": 0, "system_prompts_dropped": 0, "hasher": hashlib.sha256()}
        for name in SPLITS
    }
    tmp_paths: dict[str, Path] = {}
    handles: dict[str, Any] = {}

    total_target = min(est_rows, max_rows) if (est_rows and max_rows) else (max_rows or est_rows)
    progress = tqdm(total=total_target, desc="Filtering Nemotron-v2 IT", unit="rows")

    def _consume_batch(results: list[dict[str, Any]]) -> None:
        for res in results:
            counts["total_scanned"] += 1
            if res["status"] == "rejected":
                reason = res["reason"]
                counts[reason] += 1
                if reason == "excluded_by_category" and res.get("detail"):
                    excluded_categories[res["detail"]] += 1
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
            prompt_hash = res["prompt_hash"]
            if prompt_hash is not None and prompt_hash in seen_prompt_hashes:
                counts["prompt_duplicates_removed"] += 1
                continue
            seen_hashes.add(content_hash)
            if prompt_hash is not None:
                seen_prompt_hashes.add(prompt_hash)

            if res["empty_sys_stripped"]:
                counts["empty_system_prompts_stripped"] += 1
            if res["control_sys_stripped"]:
                counts["nemotron_control_system_prompts_stripped"] += 1
            if res["think_stripped"]:
                counts["think_blocks_stripped"] += 1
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
                "id": f"nemotron_v2_it_{content_hash[:16]}",
                "messages": final_messages,
                "system_prompt_dropped": dropped_system,
                "source_dataset": "nemotron-v2-it",
            }
            if res["reasoning"]:
                record["reasoning"] = res["reasoning"]
                kept_reasoning[res["reasoning"]] += 1
            if res["generator"]:
                record["generator"] = res["generator"]
                kept_generators[res["generator"]] += 1
            if res["category"]:
                record["category"] = res["category"]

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
                "category_res": _compile_patterns(exclude_category_patterns),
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
        "dataset": "nemotron-v2-it",
        "split_strategy": "deterministic_hash_after_filter_and_dedup",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(resolved_input),
        "input_files": [p.name for p in data_files],
        "input_schema": schema,
        "reasoning_mode": reasoning_mode,
        "use_content_filter": use_content_filter,
        "content_filter_config": {
            "code_threshold": content_filter_config.code_threshold,
            "math_threshold": content_filter_config.math_threshold,
            "stem_calc_threshold": content_filter_config.stem_calc_threshold,
            "filter_code": content_filter_config.filter_code,
            "filter_math": content_filter_config.filter_math,
            "filter_stem_calc": content_filter_config.filter_stem_calc,
            "filter_non_italian": content_filter_config.filter_non_italian,
        },
        "dedup_single_turn_prompts": dedup_single_turn_prompts,
        "seed": seed,
        "validation_fraction": val_fraction,
        "test_fraction": test_fraction,
        "drop_system_prob": drop_system_prob,
        "actual_system_drop_fraction": actual_drop_rate,
        "counts": dict(sorted(counts.items())),
        "excluded_by_category_top": dict(excluded_categories.most_common(20)),
        "invalid_structure_breakdown": dict(invalid_structure_breakdown.most_common(20)),
        "kept_by_reasoning": dict(kept_reasoning),
        "kept_by_generator_top": dict(kept_generators.most_common(20)),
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

    print(f"\n=== Filtered Nemotron-v2 IT SFT Dataset: {resolved_output} ===")
    print(
        f"Scanned: {counts['total_scanned']:,} | Kept: {counts['kept']:,} | "
        f"Control sys stripped: {counts['nemotron_control_system_prompts_stripped']:,} | "
        f"<think> stripped: {counts['think_blocks_stripped']:,} | "
        f"Content(code/math/stem/lang): "
        f"{counts['excluded_by_content_code']:,}/{counts['excluded_by_content_math']:,}/"
        f"{counts['excluded_by_content_stem_calc']:,}/{counts['excluded_by_content_non_italian']:,} | "
        f"Dups(msg/prompt): {counts['duplicates_removed']:,}/{counts['prompt_duplicates_removed']:,}"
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
            "Filter math, programming, quantitative STEM calculations, and non-Italian rows "
            "from NVIDIA Nemotron-Post-Training-Dataset-v2 (multilingual_it), strip control/"
            "thinking tags, deduplicate, and write train/validation/test JSONL splits."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Source Nemotron multilingual_it directory or file (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination splits directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--reasoning-mode",
        choices=("strip", "off-only", "keep"),
        default=DEFAULT_REASONING_MODE,
        help=(
            "How to handle Nemotron <think> traces: 'strip' removes <think>...</think> and "
            "keeps final answers, 'off-only' drops reasoning-on rows, 'keep' retains traces (default: strip)"
        ),
    )
    parser.add_argument(
        "--messages-column",
        default=None,
        help="Override auto-detected messages column name",
    )
    parser.add_argument(
        "--exclude-category-pattern",
        action="append",
        default=[],
        help="Additional case-insensitive regex to exclude by category column if present",
    )
    parser.add_argument(
        "--no-default-exclusions",
        action="store_true",
        help="Disable default category regex exclusions",
    )
    parser.add_argument(
        "--no-content-filter",
        action="store_true",
        help="Disable multi-signal content-based math/code/STEM/language classifier",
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
        "--no-dedup-prompts",
        action="store_true",
        help="Disable single-turn user prompt deduplication (which collapses reasoning-on/off pairs)",
    )
    parser.add_argument(
        "--prompt-dedup-min-chars",
        type=int,
        default=DEFAULT_PROMPT_DEDUP_MIN_CHARS,
        help=f"Minimum user prompt length for single-turn prompt dedup (default: {DEFAULT_PROMPT_DEDUP_MIN_CHARS})",
    )
    parser.add_argument(
        "--drop-system-prob",
        type=float,
        default=DEFAULT_DROP_SYSTEM_PROB,
        help=f"Probability of dropping a non-control system message (default: {DEFAULT_DROP_SYSTEM_PROB})",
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
    cat_pats = (
        list(args.exclude_category_pattern)
        if args.no_default_exclusions
        else [*DEFAULT_EXCLUDED_CATEGORY_PATTERNS, *args.exclude_category_pattern]
    )
    content_cfg = sft_content_filters.ContentFilterConfig(
        code_threshold=args.code_threshold,
        math_threshold=args.math_threshold,
        stem_calc_threshold=args.stem_threshold,
        filter_stem_calc=not args.keep_stem_calc,
        filter_non_italian=not args.no_language_filter,
    )
    filter_nemotron_sft(
        input_path=args.input,
        output_dir=args.output_dir,
        reasoning_mode=args.reasoning_mode,
        messages_column=args.messages_column,
        exclude_category_patterns=cat_pats,
        use_content_filter=not args.no_content_filter,
        content_filter_config=content_cfg,
        dedup_single_turn_prompts=not args.no_dedup_prompts,
        prompt_dedup_min_chars=args.prompt_dedup_min_chars,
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
