"""Utility functions for jfinqa lm-evaluation-harness integration.

Referenced by YAML task configs via ``!function utils.<name>``.

NOTE: The normalization and scoring logic below (_normalize,
_try_parse_number, _numerical_match) mirrors ``jfinqa._metrics``
from the canonical jfinqa package (https://github.com/ajtgjmdjp/jfinqa).
It is duplicated here so the lm-eval task remains self-contained.
When updating scoring logic, keep both copies in sync.

Since v0.4.0 three things here differ from that package: the prompt states the
table's unit, _numerical_match compares units (see _parse_quantity), and minus
signs are put in one form before that (see _normalize_sign).
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any


# Relative tolerance for numerical matching.  Two numbers are considered
# equivalent when ``|pred - gold| / |gold| <= NUMERICAL_TOLERANCE``.
# 1 % is chosen because gold answers are rounded to 1 decimal place,
# so a prediction of 10.05 % should match a gold of 10.0 %.
NUMERICAL_TOLERANCE: float = 0.01


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format a dataset row as a prompt for the LLM."""
    parts: list[str] = []

    # Pre-text paragraphs
    pre_text = doc.get("pre_text", [])
    if pre_text:
        parts.append("\n".join(pre_text))

    # Table as markdown
    headers = doc.get("table_headers", [])
    rows = doc.get("table_rows", [])

    if headers:
        header_line = "| " + " | ".join(str(h) for h in headers) + " |"
        sep_line = "| " + " | ".join("---" for _ in headers) + " |"
        row_lines = ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
        # The unit of the table's amounts, in the form used by the original filings
        scale = doc.get("scale", "")
        unit_lines = [f"(単位: {scale})"] if scale else []
        parts.append("\n".join([*unit_lines, header_line, sep_line, *row_lines]))

    # Post-text paragraphs
    post_text = doc.get("post_text", [])
    if post_text:
        parts.append("\n".join(post_text))

    # Question
    question = doc.get("question", "")
    parts.append(f"Question: {question}\nAnswer:")

    return "\n\n".join(parts)


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """Score a model response against the gold answer."""
    gold = doc.get("answer", "")
    predicted = results[0] if results else ""
    predicted = _extract_answer(predicted)

    em = 1.0 if _normalize(predicted) == _normalize(gold) else 0.0
    predicted, gold = _normalize_sign(predicted), _normalize_sign(gold)
    # An amount without a unit is in the unit of the table
    scale = doc.get("scale", "")
    if _parse_quantity(gold) is None and _parse_quantity(gold + scale):
        gold += scale
    nm = 1.0 if _numerical_match(predicted, gold) else 0.0

    return {"exact_match": em, "numerical_match": nm}


def _extract_answer(text: str) -> str:
    """Extract the answer from model output."""
    match = re.search(r"(?:Answer|answer|A|回答)\s*[:\uff1a]\s*(.+)", text)
    if match:
        return match.group(1).strip()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _normalize(text: str) -> str:
    """Normalize an answer for comparison."""
    s = text.strip()
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"^[△▲]", "-", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    if s.endswith("しました"):
        s = s.removesuffix("しました")
    elif s.endswith("した"):
        s = s.removesuffix("した")
    return s.lower().strip()


def _normalize_sign(text: str) -> str:
    """Write minus signs as "-", with no space between a leading sign and its number."""
    s = text.strip().replace("\u2212", "-")
    return re.sub(r"^[-\uff0d△▲]\s*(?=\d)", "-", s)


_UNIT_SUFFIXES = (
    "百万円",
    "千円",
    "億円",
    "兆円",
    "円",
    "ドル",
    "ポイント",
    "pt",
    "bps",
)

_KANJI_MULTIPLIERS: dict[str, int] = {
    "千": 1_000,
    "百万": 1_000_000,
    "億": 100_000_000,
    "兆": 1_000_000_000_000,
}


def _try_parse_number(text: str) -> float | None:
    """Try to extract a number from text."""
    s = _normalize(text)
    for suffix in _UNIT_SUFFIXES:
        s = s.removesuffix(suffix)

    for kanji, multiplier in _KANJI_MULTIPLIERS.items():
        if kanji in s:
            num_part = s.replace(kanji, "").strip()
            num_part = re.sub(r"[^\d.\-+]", "", num_part)
            try:
                return float(num_part) * multiplier
            except ValueError:
                return None

    is_percent = s.endswith("%")
    if is_percent:
        s = s.removesuffix("%")

    s = re.sub(r"[^\d.\-+]", "", s)
    try:
        return float(s)
    except ValueError:
        return None


_MULTIPLIERS: dict[str, float] = {
    "十": 1e1,
    "百": 1e2,
    "千": 1e3,
    "万": 1e4,
    "億": 1e8,
    "兆": 1e12,
}

# Unit -> (kind, size). Only units of the same kind can be compared.
_UNITS: dict[str, tuple[str, float]] = {
    "円": ("yen", 1.0),
    "ドル": ("dollar", 1.0),
    "%": ("ratio", 1.0),
    "パーセント": ("ratio", 1.0),
    "ポイント": ("ratio", 1.0),
    "pt": ("ratio", 1.0),
    "bps": ("ratio", 0.01),
}

_NUMBER = r"\d+(?:\.\d+)?"
_MULTIPLIED = rf"({_NUMBER})\s*([十百千]?[万億兆]|[十百千])\s*"
_UNIT = "|".join(_UNITS)
# A text with a single quantity in a single unit, e.g. "約32億3400万円の増加"
_QUANTITY = re.compile(
    rf"[^\d\-]*(?P<sign>-?)(?=\d)(?P<multiplied>(?:{_MULTIPLIED})*)"
    rf"(?P<rest>{_NUMBER})?\s*(?P<unit>{_UNIT})?(?!.*(?:{_UNIT}))\D*"
)


def _parse_quantity(text: str) -> tuple[str, float] | None:
    """Read a quantity that states its unit, as (kind of unit, value in that kind).

    "3,234百万円" and "32億3,400万円" both give ("yen", 3234000000.0).
    """
    match = _QUANTITY.fullmatch(_normalize(text))
    if match is None:
        return None
    value = float(match["rest"] or 0)
    for number, multiplier in re.findall(_MULTIPLIED, match["multiplied"]):
        value += float(number) * math.prod(_MULTIPLIERS[c] for c in multiplier)
    # "32億" on its own is an amount of money
    unit = match["unit"] or ("円" if match["multiplied"] else None)
    if unit is None:
        return None
    kind, size = _UNITS[unit]
    return kind, (-value if match["sign"] else value) * size


def _numerical_match(
    predicted: str, gold: str, tolerance: float = NUMERICAL_TOLERANCE
) -> bool:
    """Check numerical equivalence within *tolerance* (relative)."""
    pred_num = _try_parse_number(predicted)
    gold_num = _try_parse_number(gold)

    pred_quantity = _parse_quantity(predicted)
    gold_quantity = _parse_quantity(gold)
    # A prediction without a unit is taken to be in the gold's unit
    if pred_quantity and gold_quantity:
        pred_kind, pred_num = pred_quantity
        gold_kind, gold_value = gold_quantity
        if pred_kind != gold_kind:
            return False
        if gold_num and gold_value:
            # Express the prediction in the gold's unit
            pred_num *= gold_num / gold_value

    if pred_num is None or gold_num is None:
        return _normalize(predicted) == _normalize(gold)

    if gold_num == 0:
        return pred_num == 0

    return abs(pred_num - gold_num) / abs(gold_num) <= tolerance
