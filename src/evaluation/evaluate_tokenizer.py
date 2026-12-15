"""Intrinsic tokenizer evaluation and compression diagnostics for SentencePiece tokenizers.

Implements metrics and sanity checks inspired by:
- TokEval: A Tokenizer Evaluation Suite (2026) — information-theoretic health
  (vocab utilization, Renyi efficiency, unigram/bigram/trigram entropy), word/morphological
  efficiency (fertility, compression rate, Italian morpheme boundary alignment), and
  structural sanity checks (UTF-8 integrity, round-trip reconstruction, whitespace/newline
  preservation, Italian elisions, digit/3-digit boundary alignment).
- Tokenizer Myths and Where To Find Them (2026) — BPB decomposition into untrained/uniform,
  unigram, bigram, and trigram baselines alongside optional trained-model validation loss.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import sentencepiece as spm


WORD_RE = re.compile(r"\S+")
ALPHA_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

# Curated Italian morphologically segmented benchmark: (word, [morphemes...])
# Covers productive derivational suffixes, inflectional endings, prefixes, and clitics.
ITALIAN_MORPH_BENCHMARK: list[tuple[str, list[str]]] = [
    # Derivational suffixes
    ("organizzazione", ["organizz", "azione"]),
    ("informazione", ["inform", "azione"]),
    ("comunicazione", ["comunic", "azione"]),
    ("costituzione", ["costitu", "zione"]),
    ("amministrazione", ["amministr", "azione"]),
    ("internazionale", ["inter", "nazion", "ale"]),
    ("nazionale", ["nazion", "ale"]),
    ("generale", ["gener", "ale"]),
    ("naturalmente", ["natural", "mente"]),
    ("rapidamente", ["rapida", "mente"]),
    ("completamente", ["completa", "mente"]),
    ("probabilmente", ["probabil", "mente"]),
    ("difficilmente", ["difficil", "mente"]),
    ("possibilità", ["possibil", "ità"]),
    ("responsabilità", ["responsabil", "ità"]),
    ("università", ["univers", "ità"]),
    ("attività", ["attiv", "ità"]),
    ("velocità", ["veloc", "ità"]),
    ("comprensibile", ["comprens", "ibile"]),
    ("disponibile", ["dispon", "ibile"]),
    ("impossibile", ["im", "possibil", "e"]),
    ("incredibile", ["in", "cred", "ibile"]),
    ("capitalismo", ["capital", "ismo"]),
    ("giornalista", ["giornal", "ista"]),
    ("lavoratore", ["lavor", "atore"]),
    ("ricercatore", ["ricerc", "atore"]),
    ("ricercatrice", ["ricerc", "atrice"]),
    ("importanza", ["import", "anza"]),
    ("differenza", ["differ", "enza"]),
    ("conoscenza", ["conosc", "enza"]),
    ("cambiamento", ["cambia", "mento"]),
    ("funzionamento", ["funziona", "mento"]),
    ("sviluppamento", ["sviluppa", "mento"]),
    ("sicurezza", ["sicur", "ezza"]),
    ("bellezza", ["bell", "ezza"]),
    ("grandissimo", ["grand", "issimo"]),
    ("importantissimo", ["important", "issimo"]),
    # Inflectional verb morphology
    ("parlavamo", ["parl", "avamo"]),
    ("mangiavano", ["mangi", "avano"]),
    ("arriveranno", ["arriv", "eranno"]),
    ("potrebbero", ["potr", "ebbero"]),
    ("dovrebbero", ["dovr", "ebbero"]),
    ("vorrebbero", ["vorr", "ebbero"]),
    ("costruiremo", ["costru", "iremo"]),
    ("scrivevano", ["scriv", "evano"]),
    # Productive prefixes
    ("ricostruzione", ["ri", "costru", "zione"]),
    ("riorganizzazione", ["ri", "organizz", "azione"]),
    ("disorganizzazione", ["dis", "organizz", "azione"]),
    ("preoccupazione", ["pre", "occup", "azione"]),
    ("sottovalutare", ["sotto", "valut", "are"]),
    ("collaborazione", ["col", "labor", "azione"]),
    ("contromisura", ["contro", "misura"]),
    ("autodeterminazione", ["auto", "determin", "azione"]),
    # Clitics
    ("farlo", ["far", "lo"]),
    ("dirmelo", ["dir", "me", "lo"]),
    ("vedersi", ["veder", "si"]),
    ("dargli", ["dar", "gli"]),
    ("trovarla", ["trovar", "la"]),
    ("prenderne", ["prender", "ne"]),
    ("ricordarsi", ["ricordar", "si"]),
]

ITALIAN_ACCENTED_WORDS: list[str] = [
    "è",
    "perché",
    "città",
    "più",
    "così",
    "però",
    "può",
    "università",
    "società",
    "attività",
    "possibilità",
    "già",
    "lì",
    "là",
    "né",
    "sé",
    "affinché",
    "poiché",
    "benché",
    "virtù",
    "qualità",
    "libertà",
    "verità",
    "È",
    "Però",
    "Città",
]

ITALIAN_ELISIONS: list[str] = [
    "l'amico",
    "l'Italia",
    "dell'anno",
    "nell'ambito",
    "all'interno",
    "un'altra",
    "c'è",
    "d'accordo",
    "sull'isola",
    "quell'uomo",
]

NUMBER_SAMPLES: list[str] = [
    "0",
    "7",
    "42",
    "123",
    "2026",
    "12345",
    "123456",
    "1234567",
    "12345678",
    "123456789",
    "1000000",
    "9876543210",
    "3.14159265",
    "1,234,567",
]


def load_texts_from_jsonl(
    path: Path,
    *,
    text_field: str = "text",
    max_docs: int = 2000,
    max_bytes: int | None = None,
    skip_docs: int = 0,
) -> list[str]:
    texts: list[str] = []
    total_bytes = 0
    with path.open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx < skip_docs:
                continue
            row = json.loads(line)
            text = row.get(text_field)
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if not stripped:
                continue
            b = len(stripped.encode("utf-8"))
            if max_bytes is not None and total_bytes + b > max_bytes and texts:
                break
            texts.append(stripped)
            total_bytes += b
            if len(texts) >= max_docs:
                break
    return texts


def load_texts_from_parquet(
    path: Path,
    *,
    text_field: str = "text",
    max_docs: int = 2000,
    max_bytes: int | None = None,
    skip_docs: int = 0,
) -> list[str]:
    import pyarrow.parquet as pq

    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    texts: list[str] = []
    total_bytes = 0
    seen = 0
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        if text_field not in pf.schema_arrow.names:
            raise ValueError(
                f"Column {text_field!r} not in {fpath}; available: {pf.schema_arrow.names}"
            )
        for batch in pf.iter_batches(batch_size=1024, columns=[text_field]):
            for val in batch.column(0).to_pylist():
                if not isinstance(val, str):
                    continue
                stripped = val.strip()
                if not stripped:
                    continue
                if seen < skip_docs:
                    seen += 1
                    continue
                b = len(stripped.encode("utf-8"))
                if max_bytes is not None and total_bytes + b > max_bytes and texts:
                    return texts
                texts.append(stripped)
                total_bytes += b
                seen += 1
                if len(texts) >= max_docs:
                    return texts
    return texts


def renyi_entropy(counts: Counter[int], total: int, alpha: float) -> float:
    if total <= 0:
        return 0.0
    if abs(alpha - 1.0) < 1e-9:
        return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
    s = sum((c / total) ** alpha for c in counts.values() if c > 0)
    if s <= 0.0:
        return 0.0
    return math.log2(s) / (1.0 - alpha)


def evaluate_italian_morphology(sp: spm.SentencePieceProcessor) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    whole_words = 0
    exact_matches = 0
    total_split_words = 0
    examples: list[dict[str, Any]] = []

    for word, morphemes in ITALIAN_MORPH_BENCHMARK:
        # Encode with leading space (typical in-sentence Italian context)
        pieces = sp.encode(" " + word, out_type=str)
        # Reconstruct character offsets of internal boundaries inside `word`
        # Strip leading SentencePiece metaspace '▁'
        cleaned = [p.replace("▁", "") for p in pieces]
        cleaned = [p for p in cleaned if p]

        gold_boundaries: set[int] = set()
        pos = 0
        for m in morphemes[:-1]:
            pos += len(m)
            gold_boundaries.add(pos)

        pred_boundaries: set[int] = set()
        pos = 0
        rebuilt = "".join(cleaned)
        if rebuilt == word:
            for p in cleaned[:-1]:
                pos += len(p)
                pred_boundaries.add(pos)
        else:
            # Byte-fallback or normalization altered spelling; approximate by piece lengths
            for p in cleaned[:-1]:
                pos += len(p)
                if 0 < pos < len(word):
                    pred_boundaries.add(pos)

        if len(cleaned) == 1:
            whole_words += 1
        else:
            total_split_words += 1
            tp += len(pred_boundaries & gold_boundaries)
            fp += len(pred_boundaries - gold_boundaries)
            fn += len(gold_boundaries - pred_boundaries)
            if pred_boundaries == gold_boundaries:
                exact_matches += 1

        if len(examples) < 12:
            examples.append(
                {
                    "word": word,
                    "gold": "+".join(morphemes),
                    "pred": "+".join(cleaned),
                }
            )

    # Precision/Recall/F1 on split words (MorphScore-style: penalizes misaligned splits,
    # while separately reporting whole-word retention rate).
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Also compute all-word recall (counting whole words as 0 predicted internal boundaries)
    all_fn = fn + sum(
        len(m) - 1
        for word, m in ITALIAN_MORPH_BENCHMARK
        if len([p for p in (x.replace("▁", "") for x in sp.encode(" " + word, out_type=str)) if p]) == 1
    )
    all_recall = tp / (tp + all_fn) if (tp + all_fn) > 0 else 0.0
    all_f1 = (2 * precision * all_recall / (precision + all_recall)) if (precision + all_recall) > 0 else 0.0

    return {
        "benchmark_words": len(ITALIAN_MORPH_BENCHMARK),
        "whole_word_rate": whole_words / len(ITALIAN_MORPH_BENCHMARK),
        "split_word_count": total_split_words,
        "split_exact_match_rate": exact_matches / total_split_words if total_split_words else 0.0,
        "morph_boundary_precision": precision,
        "morph_boundary_recall_split": recall,
        "morph_boundary_f1_split": f1,
        "morph_boundary_f1_all": all_f1,
        "sample_splits": examples,
    }


def run_sanity_checks(sp: spm.SentencePieceProcessor, texts: list[str]) -> dict[str, Any]:
    vocab_size = sp.get_piece_size()

    # 1. Special token IDs check
    expected_specials = {
        "unk": (0, sp.unk_id()),
        "bos": (1, sp.bos_id()),
        "eos": (2, sp.eos_id()),
        "pad": (3, sp.pad_id()),
        "<system>": (4, sp.piece_to_id("<system>")),
        "<user>": (5, sp.piece_to_id("<user>")),
        "<assistant>": (6, sp.piece_to_id("<assistant>")),
    }
    special_ok = all(exp == got for exp, got in expected_specials.values())

    # 2. Vocabulary UTF-8 integrity & byte-fallback tokens
    byte_tokens = 0
    control_or_special = 0
    valid_utf8_pieces = 0
    for i in range(vocab_size):
        piece = sp.id_to_piece(i)
        if BYTE_TOKEN_RE.match(piece):
            byte_tokens += 1
        elif sp.is_control(i) or sp.is_unknown(i) or sp.is_unused(i):
            control_or_special += 1
        else:
            try:
                piece.encode("utf-8").decode("utf-8")
                valid_utf8_pieces += 1
            except UnicodeError:
                pass

    # 3. Italian accented characters integrity
    accented_byte_fallback_words: list[str] = []
    accented_details: dict[str, list[str]] = {}
    for w in ITALIAN_ACCENTED_WORDS:
        pieces = sp.encode(" " + w, out_type=str)
        accented_details[w] = pieces
        if any(BYTE_TOKEN_RE.match(p) for p in pieces):
            accented_byte_fallback_words.append(w)

    # 4. Reconstruction fidelity on held-out docs (first 500 docs)
    sample_docs = texts[:500]
    exact_rt = 0
    ws_norm_rt = 0
    newline_preserved = 0
    docs_with_newlines = 0
    for doc in sample_docs:
        decoded = sp.decode(sp.encode(doc, out_type=int))
        if decoded == doc:
            exact_rt += 1
        if " ".join(decoded.split()) == " ".join(doc.split()):
            ws_norm_rt += 1
        if "\n" in doc:
            docs_with_newlines += 1
            if "\n" in decoded:
                newline_preserved += 1

    # 5. Whitespace & newline probes
    ws_probes = {
        "newline_single": sp.encode("ciao\nmondo", out_type=str),
        "newline_double": sp.encode("ciao\n\nmondo", out_type=str),
        "newline_roundtrip_ok": sp.decode(sp.encode("ciao\nmondo", out_type=int)) == "ciao\nmondo",
        "two_spaces_roundtrip_ok": sp.decode(sp.encode("ciao  mondo", out_type=int)) == "ciao  mondo",
        "four_spaces_roundtrip_ok": sp.decode(sp.encode("ciao    mondo", out_type=int)) == "ciao    mondo",
        "tab_roundtrip_ok": sp.decode(sp.encode("ciao\tmondo", out_type=int)) == "ciao\tmondo",
        "leading_space_diff": {
            "no_space": sp.encode("casa", out_type=str),
            "with_space": sp.encode(" casa", out_type=str),
        },
    }

    # 6. Italian elision handling
    elision_splits = {w: sp.encode(" " + w, out_type=str) for w in ITALIAN_ELISIONS}
    elision_clean_apostrophe = sum(
        1
        for pieces in elision_splits.values()
        if any("'" in p for p in pieces) and not any(BYTE_TOKEN_RE.match(p) for p in pieces)
    )

    # 7. Digit & 3-digit boundary alignment
    number_splits: dict[str, list[str]] = {}
    single_digit_consistent = True
    three_digit_aligned = 0
    multi_digit_count = 0
    for num in NUMBER_SAMPLES:
        pieces = sp.encode(" " + num, out_type=str)
        cleaned = [p.replace("▁", "") for p in pieces if p.replace("▁", "")]
        number_splits[num] = cleaned
        if num.isdigit():
            if any(len(p) > 1 for p in cleaned):
                single_digit_consistent = False
            if len(num) >= 4:
                multi_digit_count += 1
                # Check if splits align with right-to-left 3-digit groups (thousands separators)
                # or clean 1-digit splits
                if all(len(p) == 1 for p in cleaned):
                    three_digit_aligned += 1
                else:
                    # Check if every chunk except possibly the leftmost has length 3
                    if all(len(p) == 3 for p in cleaned[1:]) and 1 <= len(cleaned[0]) <= 3:
                        three_digit_aligned += 1

    return {
        "special_tokens_ok": special_ok,
        "special_tokens": {k: {"expected": e, "got": g} for k, (e, g) in expected_specials.items()},
        "vocab_byte_fallback_tokens": byte_tokens,
        "vocab_valid_utf8_rate": (valid_utf8_pieces + byte_tokens + control_or_special) / vocab_size,
        "italian_accented_integrity_rate": 1.0 - (len(accented_byte_fallback_words) / len(ITALIAN_ACCENTED_WORDS)),
        "italian_accented_byte_fallback_words": accented_byte_fallback_words,
        "reconstruction_exact_rate": exact_rt / len(sample_docs) if sample_docs else 0.0,
        "reconstruction_ws_norm_rate": ws_norm_rt / len(sample_docs) if sample_docs else 0.0,
        "newline_preserved_doc_rate": (
            newline_preserved / docs_with_newlines if docs_with_newlines else None
        ),
        "whitespace_probes": ws_probes,
        "elision_clean_rate": elision_clean_apostrophe / len(ITALIAN_ELISIONS),
        "elision_splits": elision_splits,
        "single_digit_per_token": single_digit_consistent,
        "three_digit_boundary_alignment_rate": (
            three_digit_aligned / multi_digit_count if multi_digit_count else 0.0
        ),
        "number_splits": number_splits,
    }


def evaluate_tokenizer(
    model_path: Path,
    texts: list[str],
    *,
    val_loss: float | None = None,
    renyi_alpha: float = 2.5,
) -> dict[str, Any]:
    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    vocab_size = sp.get_piece_size()

    unigram_counts: Counter[int] = Counter()
    bigram_counts: Counter[tuple[int, int]] = Counter()
    trigram_counts: Counter[tuple[int, int, int]] = Counter()
    bigram_ctx_counts: Counter[int] = Counter()
    trigram_ctx_counts: Counter[tuple[int, int]] = Counter()

    total_tokens = 0
    total_bytes = 0
    total_chars = 0
    total_words = 0
    total_alpha_words = 0
    total_alpha_tokens = 0
    continued_alpha_words = 0
    byte_fallback_token_hits = 0

    byte_token_ids = {
        i for i in range(vocab_size) if BYTE_TOKEN_RE.match(sp.id_to_piece(i))
    }

    for doc in texts:
        total_bytes += len(doc.encode("utf-8"))
        total_chars += len(doc)
        total_words += len(WORD_RE.findall(doc))

        ids = sp.encode(doc, out_type=int)
        n = len(ids)
        total_tokens += n
        unigram_counts.update(ids)
        byte_fallback_token_hits += sum(1 for t in ids if t in byte_token_ids)

        if n >= 2:
            for i in range(n - 1):
                a, b = ids[i], ids[i + 1]
                bigram_counts[(a, b)] += 1
                bigram_ctx_counts[a] += 1
        if n >= 3:
            for i in range(n - 2):
                a, b, c = ids[i], ids[i + 1], ids[i + 2]
                trigram_counts[(a, b, c)] += 1
                trigram_ctx_counts[(a, b)] += 1

    # Word fertility on a sample of up to 50,000 alphabetic Italian words (fast & exact).
    # When add_dummy_prefix=True and remove_extra_whitespaces=False, encoding " " + w
    # produces a double leading space ("▁▁word"), so encode w directly if sp.encode("a")
    # already prepends the metaspace '▁'.
    word_prefix = "" if sp.encode("a", out_type=str)[0].startswith("▁") else " "
    alpha_word_budget = 50_000
    for doc in texts:
        for w in ALPHA_WORD_RE.findall(doc):
            if total_alpha_words >= alpha_word_budget:
                break
            w_ids = sp.encode(word_prefix + w, out_type=int)
            total_alpha_words += 1
            total_alpha_tokens += len(w_ids)
            if len(w_ids) > 1:
                continued_alpha_words += 1
        if total_alpha_words >= alpha_word_budget:
            break

    # Information-theoretic metrics
    active_vocab = len(unigram_counts)
    vocab_utilization = active_vocab / vocab_size
    log2_v = math.log2(vocab_size)

    h1 = renyi_entropy(unigram_counts, total_tokens, 1.0)
    h_renyi_2 = renyi_entropy(unigram_counts, total_tokens, 2.0)
    h_renyi_alpha = renyi_entropy(unigram_counts, total_tokens, renyi_alpha)

    shannon_efficiency = h1 / log2_v
    renyi_efficiency = h_renyi_alpha / log2_v
    renyi_efficiency_2 = h_renyi_2 / log2_v

    # Conditional bigram entropy H(T_t | T_{t-1}) = -sum P(a,b) log2 P(b|a)
    total_bigrams = sum(bigram_counts.values())
    h2_cond = 0.0
    if total_bigrams > 0:
        for (a, _b), c in bigram_counts.items():
            p_ab = c / total_bigrams
            p_b_given_a = c / bigram_ctx_counts[a]
            h2_cond -= p_ab * math.log2(p_b_given_a)

    # Conditional trigram entropy H(T_t | T_{t-2}, T_{t-1})
    total_trigrams = sum(trigram_counts.values())
    h3_cond = 0.0
    if total_trigrams > 0:
        for (a, b, _c), cnt in trigram_counts.items():
            p_abc = cnt / total_trigrams
            p_c_given_ab = cnt / trigram_ctx_counts[(a, b)]
            h3_cond -= p_abc * math.log2(p_c_given_ab)

    bytes_per_token = total_bytes / total_tokens if total_tokens else 0.0
    chars_per_token = total_chars / total_tokens if total_tokens else 0.0
    fertility_ws = total_tokens / total_words if total_words else 0.0
    fertility_alpha = total_alpha_tokens / total_alpha_words if total_alpha_words else 0.0
    continued_word_rate = continued_alpha_words / total_alpha_words if total_alpha_words else 0.0

    # BPB baselines (Tokenizer Myths and Where To Find Them)
    uniform_bpb = log2_v / bytes_per_token
    unigram_bpb = h1 / bytes_per_token
    bigram_bpb = h2_cond / bytes_per_token
    trigram_bpb = h3_cond / bytes_per_token

    model_section: dict[str, Any] | None = None
    if val_loss is not None:
        bits_per_token = val_loss / math.log(2.0)
        model_bpb = bits_per_token / bytes_per_token
        model_section = {
            "val_loss_nats": val_loss,
            "perplexity": math.exp(val_loss),
            "model_bits_per_token": bits_per_token,
            "model_bpb": model_bpb,
            "compression_ratio": 8.0 / model_bpb,
            "bits_saved_vs_uniform": uniform_bpb - model_bpb,
            "bits_saved_vs_unigram": unigram_bpb - model_bpb,
            "unigram_normalized_loss": bits_per_token / h1 if h1 > 0 else None,
        }

    morph = evaluate_italian_morphology(sp)
    sanity = run_sanity_checks(sp, texts)

    return {
        "tokenizer_path": str(model_path),
        "vocab_size": vocab_size,
        "corpus": {
            "documents": len(texts),
            "bytes": total_bytes,
            "characters": total_chars,
            "whitespace_words": total_words,
            "tokens": total_tokens,
        },
        "compression": {
            "bytes_per_token": bytes_per_token,
            "chars_per_token": chars_per_token,
            "fertility_ws": fertility_ws,
            "fertility_alpha": fertility_alpha,
            "continued_word_rate": continued_word_rate,
            "byte_fallback_token_rate": byte_fallback_token_hits / total_tokens if total_tokens else 0.0,
        },
        "information_theory": {
            "active_vocab": active_vocab,
            "vocabulary_utilization": vocab_utilization,
            "unigram_entropy_bits": h1,
            "shannon_efficiency": shannon_efficiency,
            "renyi_alpha": renyi_alpha,
            "renyi_entropy_bits": h_renyi_alpha,
            "renyi_efficiency": renyi_efficiency,
            "renyi_efficiency_alpha2": renyi_efficiency_2,
            "bigram_cond_entropy_bits": h2_cond,
            "trigram_cond_entropy_bits": h3_cond,
        },
        "bpb_baselines": {
            "uniform_bpb": uniform_bpb,
            "unigram_bpb": unigram_bpb,
            "bigram_bpb": bigram_bpb,
            "trigram_bpb": trigram_bpb,
        },
        "model_compression": model_section,
        "italian_morphology": morph,
        "sanity_checks": sanity,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SentencePiece tokenizers with TokEval-style metrics and BPB baselines."
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        action="append",
        required=True,
        help="Path to a SentencePiece .model file (repeatable for comparison).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="Path to a .jsonl file or Parquet file/directory of Italian text.",
    )
    parser.add_argument("--text-field", default="text", help="JSON/Parquet text column name.")
    parser.add_argument("--max-docs", type=int, default=2000, help="Max documents to evaluate.")
    parser.add_argument("--max-bytes", type=int, default=10_000_000, help="Max UTF-8 bytes to evaluate.")
    parser.add_argument("--skip-docs", type=int, default=0, help="Skip first N docs (e.g. for held-out slice).")
    parser.add_argument(
        "--val-loss",
        type=float,
        default=None,
        help="Optional validation loss (nats/token) to compute model BPB decomposition.",
    )
    parser.add_argument("--renyi-alpha", type=float, default=2.5, help="Renyi entropy order (default: 2.5).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save full JSON report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    corpus_path = args.corpus.expanduser().resolve()
    if corpus_path.suffix == ".jsonl":
        texts = load_texts_from_jsonl(
            corpus_path,
            text_field=args.text_field,
            max_docs=args.max_docs,
            max_bytes=args.max_bytes,
            skip_docs=args.skip_docs,
        )
    else:
        texts = load_texts_from_parquet(
            corpus_path,
            text_field=args.text_field,
            max_docs=args.max_docs,
            max_bytes=args.max_bytes,
            skip_docs=args.skip_docs,
        )

    if not texts:
        raise RuntimeError(f"No texts loaded from {corpus_path}")

    results = [
        evaluate_tokenizer(
            tok_path.expanduser().resolve(),
            texts,
            val_loss=args.val_loss,
            renyi_alpha=args.renyi_alpha,
        )
        for tok_path in args.tokenizer
    ]

    print(
        f"Evaluated {len(results)} tokenizer(s) on {len(texts):,} docs "
        f"({results[0]['corpus']['bytes'] / 1e6:.2f} MB UTF-8) from {corpus_path.name}\n"
    )
    header = (
        f"{'Tokenizer':28s} {'V':>6s} {'B/tok':>6s} {'Fert':>5s} {'Util%':>6s} "
        f"{'Renyi':>6s} {'H1':>5s} {'H2|1':>5s} {'UnifBPB':>7s} {'UniBPB':>6s} "
        f"{'MorphF1':>7s} {'Acc%':>5s} {'RT%':>5s}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        p = Path(r["tokenizer_path"])
        label = f"{p.parent.name}/{p.name}" if p.name == "tokenizer.model" else p.name
        c = r["compression"]
        it = r["information_theory"]
        bpb = r["bpb_baselines"]
        m = r["italian_morphology"]
        s = r["sanity_checks"]
        print(
            f"{label:28s} {r['vocab_size']:6d} {c['bytes_per_token']:6.3f} "
            f"{c['fertility_alpha']:5.2f} {it['vocabulary_utilization']*100:6.1f} "
            f"{it['renyi_efficiency']:6.3f} {it['unigram_entropy_bits']:5.2f} "
            f"{it['bigram_cond_entropy_bits']:5.2f} {bpb['uniform_bpb']:7.3f} "
            f"{bpb['unigram_bpb']:6.3f} {m['morph_boundary_f1_split']:7.3f} "
            f"{s['italian_accented_integrity_rate']*100:5.1f} "
            f"{s['reconstruction_exact_rate']*100:5.1f}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved detailed JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
