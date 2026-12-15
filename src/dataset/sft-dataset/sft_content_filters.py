"""Shared content-based filtering and Nemotron preprocessing helpers for SFT datasets."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import re
import zlib


# ---------------------------------------------------------------------------
# Nemotron control system prompt & <think> block helpers
# ---------------------------------------------------------------------------

_NEMOTRON_CONTROL_LINE_RE = re.compile(
    r"^\s*(?:"
    r"detailed\s+thinking\s+(?:on|off)"
    r"|/(?:no_think|think)"
    r"|(?:enable|disable)\s+thinking"
    r"|thinking\s*[:=]\s*(?:on|off|true|false)"
    r")\s*[.!]?\s*$",
    re.IGNORECASE,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_OPEN_THINK_TAG_RE = re.compile(r"<think>", re.IGNORECASE)
_CLOSE_THINK_TAG_RE = re.compile(r"</think>", re.IGNORECASE)
_ANY_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def is_nemotron_control_system_prompt(text: str) -> bool:
    """Return True if a system prompt is solely a Nemotron reasoning control directive."""
    return bool(_NEMOTRON_CONTROL_LINE_RE.match(text))


def clean_nemotron_system_prompt(text: str) -> tuple[str, bool]:
    """Strip empty content or Nemotron thinking directives from a system prompt.

    Returns (cleaned_text, was_modified_or_dropped).
    """
    stripped = text.strip()
    if not stripped:
        return "", True
    lines = stripped.splitlines()
    kept_lines = [line for line in lines if not _NEMOTRON_CONTROL_LINE_RE.match(line)]
    if len(kept_lines) == len(lines):
        return stripped, False
    cleaned = "\n".join(kept_lines).strip()
    return cleaned, True


def strip_think_blocks(content: str) -> tuple[str, str | None]:
    """Strip <think>...</think> blocks (including implicit-open ...</think>) from assistant text.

    Returns (cleaned_text, error_reason). error_reason is:
    - 'unclosed_think' if an unmatched <think> tag remains
    - 'empty_after_think_strip' if no visible text remains after stripping
    - None when valid
    """
    cleaned = _THINK_BLOCK_RE.sub("", content)
    if not _OPEN_THINK_TAG_RE.search(cleaned) and _CLOSE_THINK_TAG_RE.search(cleaned):
        cleaned = _CLOSE_THINK_TAG_RE.split(cleaned)[-1]
    if _ANY_THINK_TAG_RE.search(cleaned):
        return "", "unclosed_think"
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if not cleaned:
        return "", "empty_after_think_strip"
    return cleaned, None


def has_think_markup(text: str) -> bool:
    """Return True if text contains any <think> or </think> tag."""
    return bool(_ANY_THINK_TAG_RE.search(text))


# ---------------------------------------------------------------------------
# Multi-signal content classifier (Code / Math / STEM-calc / Language sanity)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContentFilterConfig:
    """Thresholds and toggles for multi-signal SFT topic and language filtering."""

    code_threshold: float = 3.0
    math_threshold: float = 3.0
    stem_calc_threshold: float = 3.5
    filter_code: bool = True
    filter_math: bool = True
    filter_stem_calc: bool = True
    filter_non_italian: bool = True
    max_non_latin_ratio: float = 0.15
    min_italian_check_words: int = 35


@dataclass(frozen=True)
class ContentFilterResult:
    """Classification output for a single normalized conversation."""

    rejected: bool
    category: str | None
    code_score: float
    math_score: float
    stem_score: float
    reasons: tuple[str, ...]


# ---- Code / Programming patterns ----

_CODE_LANGS = (
    r"python|py|python3|java|javascript|js|typescript|ts|jsx|tsx|"
    r"c|cpp|c\+\+|cxx|cc|cs|csharp|c#|go|golang|rust|rs|ruby|rb|php|"
    r"sql|mysql|postgresql|psql|sqlite|plsql|bash|sh|zsh|shell|powershell|ps1|"
    r"html|css|scss|sass|less|kotlin|kt|swift|scala|perl|lua|r|matlab|octave|"
    r"julia|haskell|hs|ocaml|elixir|erlang|dart|solidity|sol|dockerfile|"
    r"makefile|cmake|verilog|vhdl|assembly|asm|nasm|graphql|protobuf|proto|"
    r"terraform|hcl|nix|groovy|clojure|lisp|scheme|racket|fortran|cobol|zig"
)
_FENCED_LANG_CODE_RE = re.compile(
    rf"```(?:{_CODE_LANGS})(?:\s|\n|$)",
    re.IGNORECASE,
)
_FENCED_BLOCK_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_UNLABELED_CODE_INDICATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|\n)\s*(?:async\s+)?def\s+\w+\s*\("),
    re.compile(r"(?:^|\n)\s*class\s+\w+\s*[\(:{]"),
    re.compile(r"(?:^|\n)\s*(?:from\s+[\w.]+\s+)?import\s+[\w.{},*\s]+"),
    re.compile(r"(?:^|\n)\s*return\s+[^\n]+"),
    re.compile(r"(?:^|\n)\s*(?:function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=)"),
    re.compile(r"(?:^|\n)\s*#include\s*[<\"][\w./]+[>\"]"),
    re.compile(r"\b(?:SELECT|INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+TABLE)\b"),
    re.compile(r"(?:^|\n)\s*(?:public|private|protected)\s+(?:static\s+)?[\w<>\[\]]+\s+\w+"),
    re.compile(r"=>|!==|===|&&|\|\||->|::"),
    re.compile(r";\s*(?:\n|$)"),
    re.compile(r"\{\s*\n"),
)

_CODE_TASK_INTENT_RE = re.compile(
    r"\b(?:scrivi|crea|implementa|correggi|ottimizza|converti|spiega|debugga|genera|fornisci|sviluppa|riscrivi)"
    r"\b.{0,45}\b(?:"
    r"codice\s+(?:in\s+)?(?:python|java|javascript|typescript|c\+\+|c#|rust|go|php|ruby|sql|r|bash|html|css|swift|kotlin)"
    r"|script\s+(?:in\s+)?(?:python|bash|shell|powershell|javascript|php|ruby|sql)"
    r"|programma\s+(?:in\s+)?(?:python|java|javascript|c\+\+|c#|rust|go|c\b)"
    r"|funzione\s+(?:in\s+)?(?:python|java|javascript|typescript|c\+\+|c#|rust|go|php|sql)"
    r"|classe\s+(?:in\s+)?(?:python|java|javascript|typescript|c\+\+|c#)"
    r"|(?:un|una|il|lo)\s+(?:script|algoritmo|query\s+sql|regex|espressione\s+regolare|dockerfile|api\s+rest)"
    r")\b"
    r"|"
    r"\b(?:write|implement|fix|debug|refactor|optimize|create|generate)\b.{0,35}\b(?:"
    r"(?:python|java|javascript|typescript|c\+\+|c#|rust|go|sql|bash)\s+(?:code|script|program|function|class|query)"
    r"|(?:a|the)\s+(?:script|program|algorithm|sql\s+query|regex|regular\s+expression|dockerfile)"
    r")\b",
    re.IGNORECASE,
)

_CODE_LINE_SYNTAX_RE = re.compile(
    r"(?:^|\n)\s*(?:"
    r"(?:async\s+)?def\s+\w+\s*\([^)]*\)\s*(?:->\s*[^:]+)?:"
    r"|class\s+\w+(?:\([^)]*\))?\s*[:{]"
    r"|from\s+[\w.]+\s+import\s+[\w*,\s]+"
    r"|import\s+(?:os|sys|re|math|json|time|datetime|pathlib|typing|collections|itertools|functools|numpy|pandas|torch|requests|flask|fastapi|django|java\.|javax\.|scala\.|react)\b"
    r"|#include\s*[<\"][\w./]+[>\"]"
    r"|using\s+namespace\s+\w+\s*;"
    r"|public\s+(?:static\s+)?(?:void|int|long|double|boolean|String|class)\s+\w+"
    r"|function\s+\w+\s*\([^)]*\)\s*\{"
    r"|(?:const|let)\s+\w+\s*=\s*(?:async\s*)?(?:\([^)]*\)\s*=>|require\(|new\s+\w+)"
    r"|SELECT\s+.+\s+FROM\s+\w+"
    r"|CREATE\s+TABLE\s+\w+"
    r"|INSERT\s+INTO\s+\w+"
    r"|fn\s+\w+\s*\([^)]*\)\s*(?:->|\{)"
    r"|package\s+main\b"
    r")",
    re.MULTILINE,
)

_CODE_SYNTAX_TOKEN_RE = re.compile(
    r"(?:===|!==|nullptr|isinstance\s*\(|console\.log\s*\(|System\.out\.print(?:ln)?\s*\(|"
    r"printf\s*\(|std::\w+|self\.\w+|def\s+__init__|#!/usr/bin|#!/bin/bash|"
    r"&&|\|\||->\s*\w+|=>\s*\{)"
)

_CODE_TECH_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "lang_names",
        re.compile(
            r"\b(?:python|javascript|typescript|c\+\+|c#|golang|rust|kotlin|swift|php|"
            r"postgresql|mysql|sqlite|mongodb|sql\b)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "frameworks_libs",
        re.compile(
            r"\b(?:pandas|numpy|pytorch|tensorflow|scikit-learn|matplotlib|django|flask|fastapi|"
            r"react|angular|vue\.js|node\.js|express\.js|docker|kubernetes|terraform)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dev_errors_tools",
        re.compile(
            r"\b(?:stack\s+trace|traceback|nullpointerexception|typeerror|syntaxerror|"
            r"valueerror|keyerror|indexerror|segmentation\s+fault|git\s+(?:commit|merge|rebase|branch|push|pull)|"
            r"pip\s+install|npm\s+install|cargo\s+build|github|stackoverflow|json\s+schema|"
            r"endpoint\s+api|webhook|regex|espressione\s+regolare)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "cs_algorithms",
        re.compile(
            r"\b(?:complessit[àa]\s+(?:temporale|spaziale)|big[\s-]o|O\(n(?:\s*log\s*n|\^2|\s*\))|"
            r"programmazione\s+(?:dinamica|a\s+oggetti|funzionale)|albero\s+binario|"
            r"lista\s+concatenata|hash\s*map|tabella\s+hash|ricorsione|compilatore|bytecode|"
            r"ide\s+di\s+sviluppo|linguaggio\s+di\s+programmazione|codice\s+sorgente|"
            r"snippet\s+di\s+codice)\b",
            re.IGNORECASE,
        ),
    ),
)

# ---- Mathematics patterns ----

_LATEX_STRONG_MACROS_RE = re.compile(
    r"\\boxed\{"
    r"|\\begin\{(?:equation|align|aligned|gather|multline|pmatrix|bmatrix|vmatrix|matrix|cases)\*?\}"
    r"|\\(?:d?frac|tfrac)\{"
    r"|\\sqrt[\[{]"
    r"|\\(?:sum|prod|int|iint|iiint|oint|lim)_"
    r"|\\(?:partial|nabla|infty|forall|exists|mathbb|mathcal|cdot|times|div|pm|leq|geq|neq|approx|equiv)\b"
)
_DISPLAY_MATH_BLOCK_RE = re.compile(r"(?:\\\[(.+?)\\\]|\$\$(.+?)\$\$)", re.DOTALL)
_INLINE_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)")
_INLINE_DOLLAR_MATH_RE = re.compile(r"(?<!\\)(?<!\$)\$(?!\$)(?!\s)([^$\n]{1,120}(?<!\s))\$(?!\d)")
_MATH_CONTENT_MARKER_RE = re.compile(r"[\\^_=<>+*/∑∫∏√∞≤≥≠≈≡∀∃∈∉⊂⊆∪∩∂∇⇒⇔±÷]")
_PROSE_WORDS_RE = re.compile(r"[a-zA-Z]{4,}\s+[a-zA-Z]{4,}")
_CURRENCY_START_RE = re.compile(r"^\d[\d.,]*\s+[a-zA-Z]{2,}")

_UNICODE_MATH_SYMBOLS_RE = re.compile(r"[∑∫∏√∞≤≥≠≈≡∀∃∈∉⊂⊆∪∩∂∇ℝℤℕℚℂ⇒⇔∴∵±÷×]")

_MATH_TASK_INTENT_RE = re.compile(
    r"\b(?:risolvi|calcola|trova|determina|semplifica|fattorizza|dimostra|integra|deriva|valuta)\b"
    r".{0,45}\b(?:"
    r"equazion[ei]|disequazion[ei]|sistema\s+(?:lineare|di\s+equazioni)|derivat[ae]|integral[ei]|"
    r"limite\b|probabilit[àa]|determinante|matrice|matrici|autovalor[ei]|autovettor[ei]|"
    r"polinomi[o]?|espressione\s+algebrica|frazione|frazioni|logaritm[oi]|"
    r"radice\s+(?:quadrata|cubica|n-esima)|area\s+del(?:la|lo|l')?|volume\s+del(?:la|lo|l')?|"
    r"perimetro\s+del(?:la|lo|l')?|ipotenusa|catet[oi]|circonferenza|angolo|angoli|"
    r"triangolo|poligono|combinazioni|permutazioni|deviazione\s+standard|varianza|"
    r"media\s+(?:aritmetica|ponderata|geometrica)|mediana|massimo\s+comun\s+divisore|"
    r"minimo\s+comune\s+multiplo|numeri\s+primi|serie\s+(?:di\s+taylor|geometrica|aritmetica)|"
    r"progressione\s+(?:aritmetica|geometrica)|funzione\s+f\s*\(|valore\s+di\s+[xyz]\b"
    r")\b"
    r"|"
    r"\b(?:solve|compute|calculate|evaluate|simplify|factor|prove)\b.{0,35}\b(?:"
    r"equation|inequality|integral|derivative|limit|matrix|polynomial|probability|theorem"
    r")\b",
    re.IGNORECASE,
)

_ALGEBRAIC_NOTATION_RE = re.compile(
    r"(?:"
    r"\b[fghp]\s*\([xyznt]\)\s*="
    r"|\b[xyz]\s*\^\s*\d+"
    r"|\b\d+\s*[xyz]\s*[\+\-]\s*\d+\s*="
    r"|\b(?:sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|log|ln)\s*\([^)]{1,30}\)"
    r"|\bd[yf]/d[xt]\b"
    r"|\b(?:gcd|lcm|mod)\s*\("
    r")"
)

_ARITHMETIC_STEP_RE = re.compile(
    r"(?:^|\n)\s*[^a-zA-Z\n]{0,20}\d+(?:[.,]\d+)?\s*[\+\-\*/×÷\^]\s*\d+(?:[.,]\d+)?\s*=\s*-?\d+"
)

_MATH_DOMAIN_FAMILIES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "theorems_calculus",
        re.compile(
            r"\b(?:teorema\s+di\s+(?:pitagora|talete|fermat|bayes|rolle|lagrange|cauchy|euclide|euler[o]?|g[öo]del|bolzano)|"
            r"equazione\s+(?:differenziale|di\s+secondo\s+grado|lineare|parametrica)|"
            r"calcolo\s+(?:differenziale|integrale|combinatorio|delle\s+probabilit[àa]|matriciale|vettoriale))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "algebra_geometry",
        re.compile(
            r"\b(?:algebra\s+(?:lineare|astratta|booleana)|"
            r"geometria\s+(?:analitica|euclidea|proiettiva|differenziale)|"
            r"spazio\s+vettoriale|coefficiente\s+binomiale|trigonometria|asintoto|"
            r"numeri\s+complessi|unit[àa]\s+immaginaria|polinomio|monomio)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "probability_stats",
        re.compile(
            r"\b(?:distribuzione\s+(?:normale|gaussiana|binomiale|di\s+poisson)|"
            r"test\s+di\s+ipotesi|p-value|regressione\s+lineare|deviazione\s+standard|"
            r"variabile\s+casuale|funzione\s+di\s+densit[àa])\b",
            re.IGNORECASE,
        ),
    ),
)

# ---- Quantitative STEM Calculation patterns ----

_STEM_CALC_INTENT_RE = re.compile(
    r"\b(?:calcola|trova|determina|ricava)\b.{0,45}\b(?:"
    r"accelerazione|velocit[àa]\s+(?:finale|iniziale|media|angolare)|"
    r"forza\s+(?:risultante|centripeta|gravitazionale|elettrica|magnetica)|"
    r"energia\s+(?:cinetica|potenziale|meccanica|termica)|"
    r"lavoro\s+compiuto|potenza\s+(?:dissipata|assorbita|elettrica)|"
    r"corrente\s+elettrica|resistenza\s+equivalente|tensione\s+elettrica|"
    r"campo\s+(?:elettrico|magnetico|gravitazionale)|"
    r"entalpia|entropia|molarit[àa]|numero\s+di\s+moli|massa\s+molare|"
    r"concentrazione\s+molare|stechiometria|lunghezza\s+d['’]onda|"
    r"momento\s+(?:angolare|torcente|d['’]inerzia)"
    r")\b",
    re.IGNORECASE,
)

_SCIENTIFIC_UNITS_RE = re.compile(
    r"(?:"
    r"\b\d+(?:[.,]\d+)?\s*(?:m/s\^?2|m/s|mol/L|g/mol|kJ/mol|J/mol|N/m\^?2|"
    r"kg/m\^?3|rad/s|kHz|MHz|GHz|kPa|MPa|mA|kV|μF|pF|mH|kΩ|eV|MeV|GeV|W/m\^?2)\b"
    r"|(?:\b\d+(?:[.,]\d+)?\s*[×x*]\s*10\^\{?-?\d+\}?)"
    r")"
)

# ---- Italian / Non-Latin language sanity ----

_ALPHA_CHAR_RE = re.compile(r"[^\W\d_]", re.UNICODE)
_LATIN_WORD_RE = re.compile(r"[a-zA-ZàèéìíîòóùúÀÈÉÌÍÎÒÓÙÚ'’]+")
_NON_LATIN_LETTER_RE = re.compile(
    r"[\u0400-\u04FF"  # Cyrillic
    r"\u0600-\u06FF"   # Arabic
    r"\u0900-\u097F"   # Devanagari
    r"\u4E00-\u9FFF"   # CJK Unified Ideographs
    r"\u3040-\u30FF"   # Hiragana / Katakana
    r"\uAC00-\uD7AF]"  # Hangul
)

_ITALIAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "che", "non", "per", "con", "una", "uno", "sono", "della", "delle", "degli",
        "dello", "nella", "nelle", "negli", "sulla", "alla", "alle", "anche", "come",
        "più", "può", "questo", "questa", "questi", "queste", "essere", "hanno",
        "fatto", "tutto", "tutti", "molto", "dove", "quando", "perché", "quindi",
        "mentre", "dopo", "prima", "senza", "tra", "fra", "nel", "nei", "sul", "sui",
        "dal", "dalla", "gli", "del", "dei", "sia", "cui", "loro", "suo", "sua",
    }
)

_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "that", "with", "this", "from", "they", "have", "which",
        "their", "would", "there", "about", "should", "could", "these", "those",
        "where", "because", "through", "between", "however", "therefore", "into",
        "your", "you", "are", "was", "were", "been", "has", "had", "does", "did",
        "will", "can", "what", "when", "why", "how",
    }
)


def _count_inline_math_hits(text: str) -> int:
    hits = len(_INLINE_PAREN_MATH_RE.findall(text))
    for match in _INLINE_DOLLAR_MATH_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        if _CURRENCY_START_RE.match(inner):
            continue
        if _PROSE_WORDS_RE.search(inner):
            continue
        if _MATH_CONTENT_MARKER_RE.search(inner) or re.fullmatch(r"[A-Za-z]", inner):
            hits += 1
    return hits


def _count_display_math_hits(text: str) -> int:
    hits = 0
    for match in _DISPLAY_MATH_BLOCK_RE.finditer(text):
        inner = (match.group(1) or match.group(2) or "").strip()
        if inner and _MATH_CONTENT_MARKER_RE.search(inner):
            hits += 1
    return hits


def _has_unlabeled_code_block(text: str) -> bool:
    for match in _FENCED_BLOCK_RE.finditer(text):
        lang = match.group(1).strip()
        if lang:
            # Already handled if it's a programming language; ignore non-code labels (e.g. markdown/txt)
            continue
        body = match.group(2)
        indicator_hits = sum(1 for pat in _UNLABELED_CODE_INDICATORS if pat.search(body))
        if indicator_hits >= 2:
            return True
    return False


def _score_code(user_text: str, conv_text: str) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []

    if _FENCED_LANG_CODE_RE.search(conv_text):
        score += 4.0
        reasons.append("code:fenced_lang_code")
    elif _has_unlabeled_code_block(conv_text):
        score += 3.5
        reasons.append("code:fenced_unlabeled_code")

    if _CODE_TASK_INTENT_RE.search(user_text):
        score += 3.5
        reasons.append("code:code_task_intent")

    line_hits = len(_CODE_LINE_SYNTAX_RE.findall(conv_text))
    if line_hits >= 2:
        score += 3.5
        reasons.append("code:code_line_syntax_multi")
    elif line_hits == 1:
        score += 2.0
        reasons.append("code:code_line_syntax")

    token_hits = len(_CODE_SYNTAX_TOKEN_RE.findall(conv_text))
    if token_hits >= 6:
        score += 3.5
        reasons.append("code:code_syntax_tokens_heavy")
    elif token_hits >= 3:
        score += 2.5
        reasons.append("code:code_syntax_tokens")

    tech_score = 0.0
    for fam_name, fam_re in _CODE_TECH_FAMILIES:
        if fam_re.search(conv_text):
            tech_score += 1.5
            reasons.append(f"code:tech_{fam_name}")
    score += min(tech_score, 4.0)

    return round(score, 3), reasons


def _score_math(user_text: str, conv_text: str) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []

    macro_hits = len(_LATEX_STRONG_MACROS_RE.findall(conv_text))
    if macro_hits >= 2:
        score += 4.0
        reasons.append("math:latex_macros_multi")
    elif macro_hits == 1:
        score += 2.5
        reasons.append("math:latex_macros")

    if _count_display_math_hits(conv_text) >= 1:
        score += 3.5
        reasons.append("math:latex_display_math")

    inline_hits = _count_inline_math_hits(conv_text)
    if inline_hits >= 2:
        score += 3.0
        reasons.append("math:latex_inline_multi")
    elif inline_hits == 1:
        score += 1.5
        reasons.append("math:latex_inline")

    uni_hits = len(_UNICODE_MATH_SYMBOLS_RE.findall(conv_text))
    if uni_hits >= 2:
        score += 3.0
        reasons.append("math:unicode_math_multi")
    elif uni_hits == 1:
        score += 1.5
        reasons.append("math:unicode_math")

    if _MATH_TASK_INTENT_RE.search(user_text):
        score += 3.5
        reasons.append("math:math_task_intent")

    alg_hits = len(_ALGEBRAIC_NOTATION_RE.findall(conv_text))
    if alg_hits >= 2:
        score += 3.0
        reasons.append("math:algebraic_notation_multi")
    elif alg_hits == 1:
        score += 1.5
        reasons.append("math:algebraic_notation")

    arith_hits = len(_ARITHMETIC_STEP_RE.findall(conv_text))
    if arith_hits >= 3:
        score += 3.0
        reasons.append("math:arithmetic_steps_multi")
    elif arith_hits == 2:
        score += 1.5
        reasons.append("math:arithmetic_steps")

    term_score = 0.0
    for fam_name, fam_re in _MATH_DOMAIN_FAMILIES:
        if fam_re.search(conv_text):
            term_score += 1.5
            reasons.append(f"math:term_{fam_name}")
    score += min(term_score, 3.5)

    return round(score, 3), reasons


def _score_stem_calc(user_text: str, conv_text: str) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []

    if _STEM_CALC_INTENT_RE.search(user_text):
        score += 2.5
        reasons.append("stem:calc_intent")

    unit_hits = len(_SCIENTIFIC_UNITS_RE.findall(conv_text))
    if unit_hits >= 4:
        score += 3.0
        reasons.append("stem:scientific_units_heavy")
    elif unit_hits >= 2:
        score += 2.0
        reasons.append("stem:scientific_units")

    return round(score, 3), reasons


def _check_non_italian(conv_text: str, config: ContentFilterConfig) -> str | None:
    alpha_count = len(_ALPHA_CHAR_RE.findall(conv_text))
    if alpha_count >= 40:
        non_latin_count = len(_NON_LATIN_LETTER_RE.findall(conv_text))
        if (non_latin_count / float(alpha_count)) > config.max_non_latin_ratio:
            return "lang:high_non_latin_script"

    words = [w.lower() for w in _LATIN_WORD_RE.findall(conv_text)]
    word_count = len(words)
    if word_count >= config.min_italian_check_words:
        it_hits = sum(1 for w in words if w in _ITALIAN_STOPWORDS)
        en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
        it_rate = it_hits / float(word_count)
        en_rate = en_hits / float(word_count)
        if it_rate < 0.03 and (en_rate >= 0.08 or (it_hits <= 1 and word_count >= 60)):
            return "lang:english_or_foreign_dominant"
    return None


def classify_conversation(
    messages: Sequence[dict[str, str]],
    config: ContentFilterConfig = ContentFilterConfig(),
) -> ContentFilterResult:
    """Classify a normalized conversation for code, math, quantitative STEM, or non-Italian text."""
    user_parts = [m["content"] for m in messages if m["role"] == "user"]
    non_system_parts = [m["content"] for m in messages if m["role"] != "system"]
    user_text = "\n".join(user_parts)
    conv_text = "\n".join(non_system_parts)

    code_score, code_reasons = _score_code(user_text, conv_text)
    math_score, math_reasons = _score_math(user_text, conv_text)
    stem_score, stem_reasons = _score_stem_calc(user_text, conv_text)

    reasons: list[str] = [*code_reasons, *math_reasons, *stem_reasons]
    category: str | None = None

    if config.filter_code and code_score >= config.code_threshold:
        category = "code"
    elif config.filter_math and math_score >= config.math_threshold:
        category = "math"
    elif config.filter_stem_calc and stem_score >= config.stem_calc_threshold:
        category = "stem_calc"
    elif config.filter_non_italian:
        lang_reason = _check_non_italian(conv_text, config)
        if lang_reason is not None:
            reasons.append(lang_reason)
            category = "non_italian"

    return ContentFilterResult(
        rejected=category is not None,
        category=category,
        code_score=code_score,
        math_score=math_score,
        stem_score=stem_score,
        reasons=tuple(reasons),
    )


# ---------------------------------------------------------------------------
# Degenerate repetition-loop detection (synthetic generator collapse)
# ---------------------------------------------------------------------------

_COMBINING_RUN_RE = re.compile(
    r"[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]{8,}"
)
_MD_DIVIDER_LINE_RE = re.compile(r"(?m)^[ \t]*[\-=*_~|:\+]{3,120}[ \t]*$")
_LONG_NONSPACE_RUN_RE = re.compile(r"(\S)\1{99,}")
_LONG_SPACE_RUN_RE = re.compile(r" {200,}")
_LONG_UNBROKEN_WORD_RE = re.compile(r"\S{200,}")
_REP_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_MARKUP_TOKENS = frozenset({"<", ">", "/", "td", "tr", "th", "li", "p", "div", "span", "br"})
_BENIGN_RUN_TOKENS = frozenset({"-", "=", "_", "*", "~"})
_MD_DIVIDER_MARKERS = ("---", "===", "___", "***", "~~~")


def _worst_zlib_window(text: str, win_chars: int = 2048) -> tuple[float, str]:
    n = len(text)
    if n <= win_chars:
        raw = text.encode("utf-8")
        return len(zlib.compress(raw, 1)) / max(1, len(raw)), text

    best_ratio = 1.0
    best_window = ""
    for start in range(0, n - win_chars + 1, win_chars):
        window = text[start : start + win_chars]
        raw = window.encode("utf-8")
        ratio = len(zlib.compress(raw, 1)) / len(raw)
        if ratio < best_ratio:
            best_ratio = ratio
            best_window = window
            if best_ratio < 0.07:
                return best_ratio, best_window

    tail = text[-win_chars:]
    raw_tail = tail.encode("utf-8")
    tail_ratio = len(zlib.compress(raw_tail, 1)) / len(raw_tail)
    if tail_ratio < best_ratio:
        return tail_ratio, tail
    return best_ratio, best_window


def detect_repetition_loop(text: str) -> str | None:
    """Return a reason tag if text exhibits degenerate generation repetition, else None."""
    if not text.isascii() and _COMBINING_RUN_RE.search(text):
        return "combining_diacritic_loop"
    if len(text) < 400:
        return None

    cleaned = text
    if any(marker in text for marker in _MD_DIVIDER_MARKERS):
        cleaned = _MD_DIVIDER_LINE_RE.sub("", text)
    if len(cleaned) < 400:
        return None

    if _LONG_NONSPACE_RUN_RE.search(cleaned) or _LONG_SPACE_RUN_RE.search(cleaned):
        return "long_char_run"

    best_ratio, best_window = _worst_zlib_window(cleaned, win_chars=2048)
    if best_ratio >= 0.25:
        return None
    if best_ratio < 0.07:
        return "extreme_low_entropy_loop"

    for match in _LONG_UNBROKEN_WORD_RE.finditer(best_window):
        word_bytes = match.group(0).encode("utf-8")
        if len(zlib.compress(word_bytes, 1)) / len(word_bytes) < 0.15:
            return "unbroken_token_loop"

    toks = _REP_TOKEN_RE.findall(best_window)
    n_toks = len(toks)
    if n_toks < 60:
        return None

    max_run = 1
    cur_run = 1
    run_tok = toks[0]
    for prev_tok, cur_tok in zip(toks, toks[1:]):
        if cur_tok == prev_tok:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
                run_tok = cur_tok
        else:
            cur_run = 1
    if max_run >= 25 and run_tok not in _BENIGN_RUN_TOKENS:
        return "token_run_loop"

    grams = Counter(tuple(toks[i : i + 4]) for i in range(n_toks - 3))
    uniq_4g_ratio = len(grams) / (n_toks - 3)
    for gram, cnt in grams.most_common(10):
        if all(tok.lower() in _MARKUP_TOKENS for tok in gram):
            continue
        if cnt >= 40:
            return "ngram_loop"
        if n_toks >= 120 and uniq_4g_ratio <= 0.15 and cnt >= 12:
            return "low_diversity_loop"
        break

    return None


def conversation_has_repetition_loop(messages: Sequence[dict[str, str]]) -> str | None:
    """Inspect all assistant turns in a conversation and return the first loop reason found."""
    for msg in messages:
        if msg.get("role") == "assistant":
            reason = detect_repetition_loop(msg["content"])
            if reason is not None:
                return reason
    return None
