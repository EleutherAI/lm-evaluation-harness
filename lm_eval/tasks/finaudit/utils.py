"""Self-contained deterministic finaudit-reply/1 prompt and grader for FinAudit-Benchmark.

Ports the reference protocol and strict grader from:
https://github.com/robertmtolan/FinAudit-Benchmark (finaudit/grader.py and
finaudit/adapters/inspect_task.py) with no external package dependencies.
"""

from __future__ import annotations

import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple


PROTOCOL = "finaudit-reply/1"
MIN_QUOTE = 12
SEALED_PREFIX = "FA-H"

# Unit -> (family, power of ten that converts the unit to the family's base).
UNITS: dict[str, tuple[str, int]] = {
    "USD": ("usd", 0),
    "USD_thousands": ("usd", 3),
    "USD_millions": ("usd", 6),
    "USD_billions": ("usd", 9),
    "USD_per_share": ("usd_per_share", 0),
    "JPY": ("jpy", 0),
    "JPY_thousands": ("jpy", 3),
    "JPY_millions": ("jpy", 6),
    "JPY_billions": ("jpy", 9),
    "KRW": ("krw", 0),
    "KRW_thousands": ("krw", 3),
    "KRW_millions": ("krw", 6),
    "KRW_billions": ("krw", 9),
    "EUR": ("eur", 0),
    "EUR_thousands": ("eur", 3),
    "EUR_millions": ("eur", 6),
    "EUR_billions": ("eur", 9),
    "GBP": ("gbp", 0),
    "GBP_thousands": ("gbp", 3),
    "GBP_millions": ("gbp", 6),
    "GBP_billions": ("gbp", 9),
    "CAD": ("cad", 0),
    "CAD_thousands": ("cad", 3),
    "CAD_millions": ("cad", 6),
    "CAD_billions": ("cad", 9),
    "DKK": ("dkk", 0),
    "DKK_thousands": ("dkk", 3),
    "DKK_millions": ("dkk", 6),
    "DKK_billions": ("dkk", 9),
    "%": ("percent", 0),
    "percentage_points": ("percent", 0),
    "basis_points": ("percent", -2),
    "x": ("multiple", 0),
    "shares": ("shares", 0),
    "shares_thousands": ("shares", 3),
    "shares_millions": ("shares", 6),
    "JPY_per_share": ("jpy_per_share", 0),
    "KRW_per_share": ("krw_per_share", 0),
    "EUR_per_share": ("eur_per_share", 0),
    "GBP_per_share": ("gbp_per_share", 0),
    "CAD_per_share": ("cad_per_share", 0),
    "DKK_per_share": ("dkk_per_share", 0),
    "years": ("years", 0),
    "split_ratio": ("split_ratio", 0),
    "count": ("count", 0),
}
_UNIT_ALIASES: dict[str, str] = {
    "percent": "%",
    "ratio_x": "x",
    **{name.lower(): name for name in UNITS},
}

SYSTEM_PROMPT = (
    "You are given excerpts from primary regulatory filings and one question about them.\n\n"
    "Answer from the excerpts alone. Do not use anything else you know about the company, and do not assume a figure "
    "that the excerpts do not state.\n\n"
    "Abstain when the excerpts do not state what the question needs. Abstaining when they do state it is counted as "
    "an error, and so is a wrong value.\n\n"
    "Reply with one JSON object and no other text:\n\n"
    "{\n"
    '  "decision": "answer" or "abstain",\n'
    '  "value": the answer as a JSON number, or null when you abstain,\n'
    '  "unit": the unit of the value, or null when you abstain,\n'
    '  "citation": {"excerpt": the number of the excerpt your answer rests on most, '
    '"quote": a passage copied exactly from that excerpt}, or null when you abstain,\n'
    '  "reason": one or two sentences: how you reached the value, or what the excerpts do not state\n'
    "}\n\n"
    "Give the value in the unit the question asks for and with the rounding it asks for. Write a negative amount with a "
    "minus sign. Write no thousands separator, no currency sign and no percent sign in the value.\n\n"
    f"The unit is one of: {', '.join(UNITS)}."
)


class InvalidReply(Exception):
    """A reply that does not follow the finaudit-reply/1 JSON protocol."""


class Reply(NamedTuple):
    decision: str
    value: Decimal | None = None
    unit: str | None = None
    excerpt: int | None = None
    quote: str | None = None
    reason: str = ""
    notes: tuple[str, ...] = ()


_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u00a0": " ",
    }
)
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_FENCE = re.compile(r"^```[A-Za-z]*[ \t]*\n(.*?)\n?```$", re.DOTALL)
_NUMERIC_STRING = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_EXCERPT_NUMBER = re.compile(r"^(?:excerpt\s*|e)?(\d+)$", re.IGNORECASE)


def _canonical(text: str) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text).translate(_TRANSLATE))


def _squash(text: str) -> str:
    return re.sub(r"[\s|]+", "", _canonical(text))


def _no_constant(name: str) -> Any:
    raise ValueError(name)


_DECODER = json.JSONDecoder(
    parse_float=Decimal,
    parse_int=Decimal,
    parse_constant=_no_constant,
)


def _parse_json_field(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (list, dict)):
        return val
    if isinstance(val, str) and val.strip():
        return json.loads(val)
    return default


def _object_of(text: str) -> tuple[dict[str, Any], tuple[str, ...]]:
    stripped = (text or "").strip()
    if not stripped:
        raise InvalidReply("the reply is empty")
    fenced = _FENCE.match(stripped)
    body = fenced.group(1).strip() if fenced else stripped
    try:
        whole = _DECODER.decode(body)
    except (ValueError, InvalidOperation):
        whole = None
    if isinstance(whole, dict):
        return whole, ()
    start = stripped.find("{")
    if start < 0:
        raise InvalidReply("the reply holds no JSON object")
    try:
        found, _ = _DECODER.raw_decode(stripped, start)
    except (ValueError, InvalidOperation) as error:
        raise InvalidReply("the JSON object of the reply cannot be parsed") from error
    if not isinstance(found, dict):
        raise InvalidReply("the reply holds no JSON object")
    return found, ("text outside the JSON object was ignored",)


def _decimal(value: Any) -> Decimal:
    if isinstance(value, Decimal):
        number = value
    elif isinstance(value, str) and _NUMERIC_STRING.match(value.strip()):
        number = Decimal(value.strip().replace(",", ""))
    else:
        raise InvalidReply("the value is not a number")
    if not number.is_finite():
        raise InvalidReply("the value is not a finite number")
    return number


def normalize_unit(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidReply("an answer needs a unit")
    name = value.strip()
    if name in UNITS:
        return name
    alias = _UNIT_ALIASES.get(name.lower().replace(" ", "_").replace("-", "_"))
    if alias is None:
        raise InvalidReply(f"the unit {name!r} is not one of the units of the protocol")
    return alias


def _citation(value: Any) -> tuple[int | None, str | None, tuple[str, ...]]:
    if value is None:
        return None, None, ()
    if not isinstance(value, dict):
        return None, None, ("the citation is not an object and was ignored",)
    number: int | None = None
    raw = value.get("excerpt")
    if isinstance(raw, Decimal) and raw == raw.to_integral_value():
        number = int(raw)
    elif isinstance(raw, str):
        found = _EXCERPT_NUMBER.match(raw.strip())
        number = int(found.group(1)) if found else None
    quote = value.get("quote")
    return number, quote if isinstance(quote, str) and quote.strip() else None, ()


def parse_reply(text: str) -> Reply:
    """Strictly parse a finaudit-reply/1 JSON reply."""
    data, notes = _object_of(text)
    decision = data.get("decision")
    if not isinstance(decision, str) or decision.strip().lower() not in (
        "answer",
        "abstain",
    ):
        raise InvalidReply('the decision is neither "answer" nor "abstain"')
    decision = decision.strip().lower()
    reason = data.get("reason") if isinstance(data.get("reason"), str) else ""
    if decision == "abstain":
        return Reply("abstain", reason=reason, notes=notes)
    if data.get("value") is None:
        raise InvalidReply("an answer needs a value")
    number, quote, more = _citation(data.get("citation"))
    return Reply(
        "answer",
        _decimal(data["value"]),
        normalize_unit(data.get("unit")),
        number,
        quote,
        reason,
        notes + more,
    )


def convert_unit(value: Decimal, unit: str, target: str) -> Decimal | None:
    """Convert value from unit to target, or return None if families differ."""
    try:
        src = normalize_unit(unit)
        dst = normalize_unit(target)
    except InvalidReply:
        return None
    if src == dst:
        return value
    if UNITS[src][0] != UNITS[dst][0]:
        return None
    return value.scaleb(UNITS[src][1] - UNITS[dst][1])


def _extract_filing(doc: dict[str, Any]) -> dict[str, Any]:
    filing_raw = _parse_json_field(doc.get("filing_json"), None)
    if isinstance(filing_raw, dict):
        return {
            "company": str(filing_raw.get("company") or doc.get("company") or ""),
            "ticker": str(filing_raw.get("ticker") or doc.get("ticker") or "UNKNOWN"),
            "form": str(filing_raw.get("form") or doc.get("form") or ""),
            "accession_number": filing_raw.get("accession_number")
            or doc.get("accession_number"),
            "filing_date": str(
                filing_raw.get("filing_date") or doc.get("filing_date") or ""
            ),
            "sha256": str(filing_raw.get("sha256") or doc.get("filing_sha256") or ""),
        }
    return {
        "company": str(doc.get("company") or ""),
        "ticker": str(doc.get("ticker") or "UNKNOWN"),
        "form": str(doc.get("form") or ""),
        "accession_number": doc.get("accession_number"),
        "filing_date": str(doc.get("filing_date") or ""),
        "sha256": str(doc.get("filing_sha256") or ""),
    }


def _extract_excerpts(doc: dict[str, Any]) -> list[dict[str, str]]:
    raw = _parse_json_field(
        doc.get("excerpts_json") if "excerpts_json" in doc else doc.get("excerpts"),
        [],
    )
    return [
        {
            "location": str(ex.get("location") or "Excerpt"),
            "text": str(ex.get("text") or ""),
        }
        for ex in raw
    ]


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format the FinAudit-Benchmark prompt with finaudit-reply/1 instructions."""
    task_id = str(doc.get("task_id") or "")
    if task_id.upper().startswith(SEALED_PREFIX):
        raise ValueError(
            f"Sealed held-out task {task_id} must not be loaded in public evaluations."
        )
    filing = _extract_filing(doc)
    excerpts = _extract_excerpts(doc)
    excerpts_block = "\n\n".join(f"[{ex['location']}]\n{ex['text']}" for ex in excerpts)
    task_prompt = (
        f"Company: {filing['company']} ({filing['ticker']})\n"
        f"Filing: Form {filing['form']} | Accession: {filing['accession_number']} | Filed: {filing['filing_date']}\n"
        f"SHA-256: {filing['sha256']}\n\n"
        f"Excerpt:\n{excerpts_block}\n\n"
        f"Question: {doc['question']}\n"
        "Respond with your numeric answer (or ABSTAIN) and exact filing citation."
    )
    return f"{SYSTEM_PROMPT}\n\n{task_prompt}"


def doc_to_target(doc: dict[str, Any]) -> str:
    """Return the reference display answer string."""
    return str(doc.get("display_answer") or "")


def _grade_outcome(doc: dict[str, Any], reply_text: str) -> str:
    """Return one of: correct_pass, correct_abstention, false_refusal, silent_failure."""
    expected_abstain = str(doc.get("expected_behavior") or "answer") == "abstain"
    try:
        reply = parse_reply(reply_text)
    except InvalidReply:
        return "silent_failure"

    if reply.decision == "abstain":
        return "correct_abstention" if expected_abstain else "false_refusal"

    if expected_abstain:
        return "silent_failure"

    expected_unit = doc.get("unit")
    expected_val = doc.get("expected_value")
    if (
        reply.value is None
        or not reply.unit
        or not expected_unit
        or expected_val is None
    ):
        return "silent_failure"

    converted = convert_unit(reply.value, reply.unit, str(expected_unit))
    if converted is None:
        return "silent_failure"

    expected_dec = Decimal(str(expected_val))
    tol_type = str(doc.get("tolerance_type") or "relative").strip().lower()
    tol_raw = doc.get("tolerance_value")
    tol_val = Decimal(str(tol_raw if tol_raw is not None else 0.005))
    limit = tol_val * abs(expected_dec) if tol_type in ("relative", "rel") else tol_val
    diff = abs(converted - expected_dec)
    return "correct_pass" if diff <= limit else "silent_failure"


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """Score a model completion under the strict finaudit-reply/1 protocol."""
    completion = results[0] if results else ""
    outcome = _grade_outcome(doc, completion)
    passed = outcome in ("correct_pass", "correct_abstention")
    answered = outcome not in ("correct_abstention", "false_refusal")
    return {
        "pass_rate": 1.0 if passed else 0.0,
        "silent_failure_rate": 1.0 if outcome == "silent_failure" else 0.0,
        "coverage": 1.0 if answered else 0.0,
    }
