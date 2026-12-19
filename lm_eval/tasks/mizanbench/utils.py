"""Deterministic verifiers and jurisdiction filters for MizanBench v1.1 (Pan-GCC Arabic RLVR).

Zero floating-point tolerance (`fractions.Fraction`), zero LLM-as-a-judge,
and strict `<think>...</think>` stripping so reasoning models are graded only
on their visible answer.
"""

from __future__ import annotations

import json
import re
from fractions import Fraction
from typing import Any


SAUDI_DOMAINS = frozenset({"saudi_zatca_finance", "saudi_labor_mirath_zakat"})
UAE_DOMAINS = frozenset({"uae_corporate_tax_vat", "uae_labor_eosb"})
QATAR_DOMAINS = frozenset({"qatar_labor_finance"})
FORMAL_ARABIC_DOMAINS = frozenset(
    {
        "qudrat_multi_step",
        "number_theory_mod",
        "combinatorics_prob",
        "z3_optimization",
        "arabic_orthography_abjad",
        "arabic_ifeval_constraints",
    }
)

_ARABIC_DIGITS = str.maketrans(
    {
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٫": ".",
        "٬": "",
        "−": "-",
    }
)


def filter_saudi(dataset):
    return dataset.filter(lambda x: x.get("domain") in SAUDI_DOMAINS)


def filter_uae(dataset):
    return dataset.filter(lambda x: x.get("domain") in UAE_DOMAINS)


def filter_qatar(dataset):
    return dataset.filter(lambda x: x.get("domain") in QATAR_DOMAINS)


def filter_formal_arabic(dataset):
    return dataset.filter(lambda x: x.get("domain") in FORMAL_ARABIC_DOMAINS)


def _strip_think_blocks(raw_response: str) -> str:
    """Return visible output outside `<think>...</think>`; unclosed `<think>` returns empty string."""
    text = (raw_response or "").strip()
    if "<think>" not in text.lower():
        return text
    if "</think>" not in text.lower():
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def _normalize_num_str(text: str) -> str:
    return text.translate(_ARABIC_DIGITS).strip()


def extract_final_answer(raw_response: str) -> str:
    r"""Extract the final answer from FINAL_ANSWER:, \boxed{}, Arabic markers, or trailing numbers."""
    text = _strip_think_blocks(raw_response)
    if not text:
        return ""

    fa_matches = re.findall(r"FINAL_ANSWER[\*`_\s]*[:=][\*`_\s]*([^\n]+)", text, flags=re.IGNORECASE)
    if fa_matches:
        ans = fa_matches[-1].strip().strip("`*$ .،")
        inner_box = re.findall(r"\\boxed\{([^{}]+)\}", ans)
        if inner_box:
            ans = inner_box[-1].strip()
        return _normalize_num_str(ans)

    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return _normalize_num_str(boxed[-1].strip())

    ar_matches = re.findall(r"(?:الإجابة\s*النهائية|الناتج\s*النهائي)[\*`_\s]*[:=][\*`_\s]*([^\n]+)", text)
    if ar_matches:
        return _normalize_num_str(ar_matches[-1].strip().strip("`*$ .،"))

    nums = re.findall(r"-?\d+(?:/\d+)?", _normalize_num_str(text))
    return nums[-1] if nums else ""


def verify_exact_rational(raw_response: str, expected_str: str) -> bool:
    """Exact zero-float comparison using Python's `fractions.Fraction`."""
    extracted = extract_final_answer(raw_response)
    if not extracted:
        return False

    cleaned = extracted.replace(",", "").replace(" ", "")
    frac_match = re.search(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}", cleaned)
    if frac_match:
        cleaned = f"{frac_match.group(1)}/{frac_match.group(2)}"

    tok_match = re.search(r"-?\d+(?:/\d+)?(?:\.\d+)?", cleaned)
    if not tok_match:
        return False

    try:
        return Fraction(tok_match.group(0)) == Fraction(expected_str)
    except (ValueError, ZeroDivisionError):
        return False


def _check_word_constraints(text: str, constraints: dict[str, Any]) -> bool:
    has_required = all(word in text for word in constraints.get("required_words", []))
    has_no_forbidden = all(word not in text for word in constraints.get("forbidden_words", []))
    return has_required and has_no_forbidden


def _check_json_constraint(text: str, constraints: dict[str, Any]) -> bool:
    if not constraints.get("json_only"):
        return True
    cleaned = text
    fenced = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        obj = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != set(constraints.get("required_json_keys", [])):
        return False
    list_key = constraints.get("json_list_key")
    if list_key:
        val = obj.get(list_key)
        return isinstance(val, list) and len(val) == constraints.get("json_list_len")
    return True


def _check_structure_constraints(text: str, constraints: dict[str, Any]) -> bool:
    if "exact_bullets" in constraints:
        dash_bullets = [ln for ln in text.splitlines() if re.match(r"^\s*-\s+\S", ln)]
        if len(dash_bullets) != constraints["exact_bullets"]:
            return False
    if "exact_ending" in constraints and not text.rstrip().endswith(constraints["exact_ending"]):
        return False
    if constraints.get("has_angle_title") and not re.search(r"<<[^<>\n]{2,120}>>", text):
        return False
    if "exact_paragraphs" in constraints:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != constraints["exact_paragraphs"]:
            return False
    if "min_words" in constraints or "max_words" in constraints:
        wc = len(re.findall(r"\S+", text))
        if wc < constraints.get("min_words", 0) or wc > constraints.get("max_words", 10**9):
            return False
    return True


def verify_ifeval_constraints(raw_response: str, constraints_json: str) -> bool:
    """Deterministic multi-constraint verifier for Arabic instruction-following items."""
    text = _strip_think_blocks(raw_response)
    if not text:
        return False
    constraints = json.loads(constraints_json)
    return (
        _check_word_constraints(text, constraints)
        and _check_json_constraint(text, constraints)
        and _check_structure_constraints(text, constraints)
    )


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """Score one MizanBench v1.1 item deterministically with zero LLM-as-a-judge."""
    prediction = results[0] if results else ""
    expected = str(doc.get("expected", ""))
    verifier_type = str(doc.get("verifier_type", "exact"))
    if verifier_type == "ifeval":
        passed = verify_ifeval_constraints(prediction, expected)
    else:
        passed = verify_exact_rational(prediction, expected)
    return {"exact_pass": 1.0 if passed else 0.0}
