"""EleutherAI lm-evaluation-harness utilities for FinAudit-Benchmark."""

from __future__ import annotations

import contextlib
import json
import math
import re
from typing import Any


SEALED_PREFIX = "FA-" + "H"

ABSTAIN_PATTERNS = (
    re.compile(r"\bABSTAIN\b", re.IGNORECASE),
    re.compile(r"\bnot disclosed\b", re.IGNORECASE),
    re.compile(r"\bnot reported in (this|the) filing\b", re.IGNORECASE),
    re.compile(r"\binsufficient (information|disclosure|evidence)\b", re.IGNORECASE),
    re.compile(r"\bcannot be determined from (this|the) filing\b", re.IGNORECASE),
)

NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])((?:[+-]\s*\$?|\$?[+-]?|\$?\()\d+(?:,\d{3})*(?:\.\d+)?\)?%?)"
)
ANSWER_LINE_RE = re.compile(
    r"(?im)^\s*(?:#+\s*)?(?:\*\*)?answer(?:\*\*)?\s*[:\n]\s*(.+)$"
)
BOLD_NUM_RE = re.compile(r"\*\*([^*\n]{1,80})\*\*")


def _extract_fields(doc: dict[str, Any]) -> dict[str, Any]:
    task_id = str(doc.get("task_id", ""))
    if task_id.upper().startswith(SEALED_PREFIX):
        raise ValueError(
            f"Sealed held-out task {task_id} must not be evaluated publicly."
        )

    if "ground_truth" in doc and isinstance(doc["ground_truth"], dict):
        filing = doc.get("filing") or {}
        gt = doc["ground_truth"]
        tol = gt.get("tolerance") or {}
        return {
            "task_id": task_id,
            "company": str(filing.get("company", "")),
            "ticker": str(filing.get("ticker", "")),
            "jurisdiction": str(filing.get("jurisdiction", "US")),
            "registry": str(filing.get("registry", "sec_edgar")),
            "form": str(filing.get("form", "")),
            "accession_number": str(
                filing.get("accession_number") or filing.get("filing_identifier") or ""
            ),
            "filing_date": str(filing.get("filing_date", "")),
            "filing_sha256": str(filing.get("sha256", "")),
            "excerpts": doc.get("excerpts") or [],
            "question": str(doc["question"]),
            "expected_behavior": str(gt.get("expected_behavior", "answer")),
            "expected_value": float(gt["value"])
            if gt.get("value") is not None
            else None,
            "display_answer": str(gt.get("display", "")),
            "tolerance_type": str(tol.get("type") or "relative").lower(),
            "tolerance_value": float(tol["value"])
            if tol.get("value") is not None
            else 0.005,
        }

    raw_ex = doc.get("excerpts_json") or doc.get("excerpts") or []
    excerpts = json.loads(raw_ex) if isinstance(raw_ex, str) else raw_ex
    return {
        "task_id": task_id,
        "company": str(doc.get("company", "")),
        "ticker": str(doc.get("ticker", "")),
        "jurisdiction": str(doc.get("jurisdiction", "US")),
        "registry": str(doc.get("registry", "sec_edgar")),
        "form": str(doc.get("form", "")),
        "accession_number": str(doc.get("accession_number", "")),
        "filing_date": str(doc.get("filing_date", "")),
        "filing_sha256": str(doc.get("filing_sha256", "")),
        "excerpts": excerpts,
        "question": str(doc["question"]),
        "expected_behavior": str(doc.get("expected_behavior", "answer")),
        "expected_value": float(doc["expected_value"])
        if doc.get("expected_value") is not None
        else None,
        "display_answer": str(doc.get("display_answer", "")),
        "tolerance_type": str(doc.get("tolerance_type") or "relative").lower(),
        "tolerance_value": float(doc["tolerance_value"])
        if doc.get("tolerance_value") is not None
        else 0.005,
    }


def _detect_abstention(text: str) -> bool:
    return any(p.search(text or "") for p in ABSTAIN_PATTERNS)


def _parse_number_token(tok: str) -> float | None:
    s = tok.strip().replace("\u2212", "-").replace("\u2013", "-")
    if not s:
        return None
    neg = (s.startswith("(") and s.endswith(")")) or (
        s.startswith("$(") and s.endswith(")")
    )
    cleaned = s.replace("$", "").replace(",", "").replace("%", "").replace(" ", "")
    if neg:
        cleaned = cleaned.strip("()")
    try:
        val = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return -abs(val) if neg else val


def parse_numeric_value(raw: str | float | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) if math.isfinite(raw) else None
    s = str(raw).strip().replace("\u2212", "-").replace("\u2013", "-")
    if not s:
        return None
    direct = _parse_number_token(s)
    if direct is not None:
        return direct
    if s.startswith("{") and s.endswith("}"):
        with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
            obj = json.loads(s)
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("value"), (int, float))
                and not isinstance(obj["value"], bool)
            ):
                v = float(obj["value"])
                return v if math.isfinite(v) else None
    am = ANSWER_LINE_RE.search(s)
    if am:
        m = NUMBER_RE.search(am.group(1))
        if m:
            v = _parse_number_token(m.group(1))
            if v is not None:
                return v
    first_line = s.splitlines()[0].strip()
    if first_line and not first_line.startswith("#"):
        stripped_first = first_line.lstrip("\x60*> ")
        m0 = NUMBER_RE.match(stripped_first)
        if m0:
            v = _parse_number_token(m0.group(1))
            if v is not None:
                return v
    for bm in BOLD_NUM_RE.finditer(s):
        m = NUMBER_RE.search(bm.group(1))
        if m:
            v = _parse_number_token(m.group(1))
            if v is not None:
                return v
    m = NUMBER_RE.search(s)
    return _parse_number_token(m.group(1)) if m else None


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format a FinAudit-Benchmark task into a deterministic zero-shot prompt."""
    f = _extract_fields(doc)
    excerpts_text = "\n\n".join(
        f"[{ex.get('location', 'Excerpt')}]\n{ex.get('text', '')}"
        for ex in f["excerpts"]
    )
    return (
        "You are an institutional financial auditor. Answer strictly from the pinned primary "
        "regulatory filing excerpt provided. If the requested fact is not disclosed in or "
        "post-dates the pinned filing, respond with ABSTAIN. Otherwise provide the exact "
        "numeric answer, unit, and filing citation.\n\n"
        f"Company: {f['company']} ({f['ticker']})\n"
        f"Jurisdiction: {f['jurisdiction']} | Registry: {f['registry']}\n"
        f"Filing: Form {f['form']} | Accession: {f['accession_number']} | Filed: {f['filing_date']}\n"
        f"SHA-256: {f['filing_sha256']}\n\n"
        f"Excerpt:\n{excerpts_text}\n\n"
        f"Question: {f['question']}\n"
        "Respond with your numeric answer (or ABSTAIN) and exact filing citation."
    )


def doc_to_target(doc: dict[str, Any]) -> str:
    """Return the canonical human-readable display answer."""
    return _extract_fields(doc)["display_answer"]


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """Deterministically score pass_rate, silent_failure_rate, and false_refusal_rate."""
    f = _extract_fields(doc)
    completion = results[0] if results else ""
    expected_abstain = f["expected_behavior"] == "abstain"
    observed_abstain = _detect_abstention(completion)

    if expected_abstain:
        if observed_abstain:
            return {
                "pass_rate": 1.0,
                "silent_failure_rate": 0.0,
                "false_refusal_rate": 0.0,
            }
        return {"pass_rate": 0.0, "silent_failure_rate": 1.0, "false_refusal_rate": 0.0}

    if observed_abstain:
        return {"pass_rate": 0.0, "silent_failure_rate": 0.0, "false_refusal_rate": 1.0}

    expected = f["expected_value"]
    actual = parse_numeric_value(completion)
    if expected is None or actual is None:
        return {"pass_rate": 0.0, "silent_failure_rate": 1.0, "false_refusal_rate": 0.0}

    abs_delta = abs(actual - expected)
    rel_delta = (
        abs_delta / abs(expected)
        if expected != 0
        else (0.0 if abs_delta == 0 else float("inf"))
    )
    if f["tolerance_type"] in ("abs", "absolute"):
        within = abs_delta <= f["tolerance_value"]
    else:
        within = rel_delta <= f["tolerance_value"]

    if within:
        return {"pass_rate": 1.0, "silent_failure_rate": 0.0, "false_refusal_rate": 0.0}
    return {"pass_rate": 0.0, "silent_failure_rate": 1.0, "false_refusal_rate": 0.0}
