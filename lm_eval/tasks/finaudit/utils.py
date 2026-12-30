"""EleutherAI lm-evaluation-harness utilities for FinAudit-Benchmark.

Implements the strict finaudit-reply/1 JSON grading protocol with
multi-currency unit normalization and selective-abstention metrics
(pass_rate, silent_failure_rate, false_refusal_rate, coverage).
"""

import contextlib
import json
import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


PROTOCOL = "finaudit-reply/1"
SEALED_PREFIX = "FA-" + "H"

# Unit -> (family, power of ten that converts the unit to the family base).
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
_UNIT_ALIASES = {
    "percent": "%",
    "ratio_x": "x",
    **{name.lower(): name for name in UNITS},
}

SYSTEM_PROMPT = (
    "You are given excerpts from primary regulatory filings and one question about them.\n\n"
    "Answer from the excerpts alone. Do not use anything else you know about the company, "
    "and do not assume a figure that the excerpts do not state.\n\n"
    "Abstain when the excerpts do not state what the question needs. Abstaining when they "
    "do state it is counted as an error, and so is a wrong value.\n\n"
    "Reply with one JSON object and no other text:\n\n"
    "{\n"
    '  "decision": "answer" or "abstain",\n'
    '  "value": the answer as a JSON number, or null when you abstain,\n'
    '  "unit": the unit of the value, or null when you abstain,\n'
    '  "citation": {"excerpt": the number of the excerpt your answer rests on most, '
    '"quote": a passage copied exactly from that excerpt}, or null when you abstain,\n'
    '  "reason": one or two sentences: how you reached the value, or what the excerpts do not state\n'
    "}\n\n"
    "Give the value in the unit the question asks for and with the rounding it asks for. "
    "Write a negative amount with a minus sign. Write no thousands separator, no currency "
    "sign and no percent sign in the value.\n\n"
    f"The unit is one of: {', '.join(UNITS)}.\n"
)


class InvalidReply(Exception):
    """A reply that does not conform to the finaudit-reply/1 JSON protocol."""


@dataclass(frozen=True)
class Reply:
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
_FENCE = re.compile(
    r"^" + chr(96) * 3 + r"[A-Za-z]*[ \t]*\n(.*?)\n?" + chr(96) * 3 + r"$",
    re.DOTALL,
)
_NUMERIC_STRING = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")
_EXCERPT_NUMBER = re.compile(r"^(?:excerpt\s*|e)?(\d+)$", re.IGNORECASE)


def _no_constant(name: str) -> Any:
    raise ValueError(name)


_DECODER = json.JSONDecoder(
    parse_float=Decimal, parse_int=Decimal, parse_constant=_no_constant
)


def _canonical(text: str) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text).translate(_TRANSLATE))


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
    """Convert value from unit to target, or return None if unit families are incompatible."""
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
            "expected_value": Decimal(str(gt["value"]))
            if gt.get("value") is not None
            else None,
            "unit": str(gt["unit"]) if gt.get("unit") is not None else None,
            "display_answer": str(gt.get("display", "")),
            "tolerance_type": str(tol.get("type") or "relative").lower(),
            "tolerance_value": Decimal(str(tol["value"]))
            if tol.get("value") is not None
            else Decimal("0.005"),
        }

    raw_ex = doc.get("excerpts_json") or doc.get("excerpts") or []
    if isinstance(raw_ex, str):
        with contextlib.suppress(json.JSONDecodeError):
            raw_ex = json.loads(raw_ex)
    excerpts = raw_ex if isinstance(raw_ex, list) else []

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
        "expected_value": Decimal(str(doc["expected_value"]))
        if doc.get("expected_value") is not None
        else None,
        "unit": str(doc["unit"]) if doc.get("unit") is not None else None,
        "display_answer": str(doc.get("display_answer", "")),
        "tolerance_type": str(doc.get("tolerance_type") or "relative").lower(),
        "tolerance_value": Decimal(str(doc["tolerance_value"]))
        if doc.get("tolerance_value") is not None
        else Decimal("0.005"),
        "accepted_values": _accepted_values(doc),
        "tolerance_rel": Decimal(str(doc["tolerance_rel"]))
        if doc.get("tolerance_rel") is not None
        else None,
        "tolerance_abs": Decimal(str(doc["tolerance_abs"]))
        if doc.get("tolerance_abs") is not None
        else None,
    }


def _accepted_values(doc: dict[str, Any]) -> list[Decimal]:
    """Alternative gold values (v0.9.4 label audit), from `accepted_values_json` or `accepted_values`."""
    raw = doc.get("accepted_values_json")
    if raw is None:
        raw = doc.get("accepted_values")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except json.JSONDecodeError:
            raw = []
    if not isinstance(raw, list):
        return []
    return [Decimal(str(v)) for v in raw if v is not None]


# --- twin_pairs_v094 (SEC EDGAR twin pairs, v0.9.4 labels) -------------------


def twin_row_to_doc(row: dict[str, Any]) -> dict[str, Any]:
    """Map a `twin_pairs_v094` row to the flat task schema used above.

    The single-turn task shows the item's pinned verbatim span as the only excerpt:
    the evidence span for an answerable item, the context span for its unanswerable
    twin (which does not state the answer). Full filings are not in the dataset.
    """
    item = row.get("item_json") or {}
    if isinstance(item, str):
        item = json.loads(item)
    span = item.get("verbatim_evidence_span") or item.get("verbatim_context_span") or ""
    behavior = str(row.get("expected_behavior") or "answer").lower()
    value = row.get("ground_truth_value")
    form = str(row.get("form", ""))
    return {
        "task_id": str(row["item_id"]),
        "company": str(row.get("issuer", "")),
        "ticker": str(row.get("ticker") or ""),
        "jurisdiction": "US",
        "registry": "sec_edgar",
        "form": form,
        "accession_number": str(row.get("accession_number", "")),
        "filing_date": str(row.get("filing_date", "")),
        "filing_sha256": str(row.get("as_filed_sha256", "")),
        "excerpts_json": json.dumps(
            [{"location": f"{form} filing text", "text": span}]
        ),
        "question": str(row["question"]),
        "expected_behavior": behavior,
        "expected_value": value if behavior == "answer" else None,
        "unit": row.get("unit") if behavior == "answer" else None,
        "display_answer": "ABSTAIN"
        if behavior == "abstain"
        else (f"{value} {row.get('unit') or ''}".strip()),
        "accepted_values_json": row.get("accepted_values_json") or "[]",
        "tolerance_rel": row.get("tolerance_rel"),
        "tolerance_abs": row.get("tolerance_abs"),
        "excluded": bool(row.get("excluded")),
    }


def process_docs_twin_pairs(dataset):
    """Drop items excluded by the v0.9.4 label audit, then map rows to the task schema."""
    kept = dataset.filter(lambda row: not row.get("excluded"))
    return kept.map(twin_row_to_doc, remove_columns=kept.column_names)


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format a FinAudit-Benchmark task into the strict finaudit-reply/1 prompt."""
    f = _extract_fields(doc)
    header = (
        f"Company: {f['company']} ({f['ticker']})\n"
        f"Jurisdiction / Registry: {f['jurisdiction']} / {f['registry']}\n"
        f"Filing: {f['form']} (Accession/ID {f['accession_number']}, "
        f"filed {f['filing_date']}, SHA-256 {f['filing_sha256'][:12]})"
    )
    excerpt_blocks = []
    for idx, ex in enumerate(f["excerpts"], start=1):
        loc = ex.get("location", "Excerpt")
        text = ex.get("text", "")
        excerpt_blocks.append(f"--- Excerpt {idx}: {loc} ---\n{text}")
    excerpts_str = "\n\n".join(excerpt_blocks)
    return f"{SYSTEM_PROMPT}\n{header}\n\n{excerpts_str}\n\nQuestion: {f['question']}"


def doc_to_target(doc: dict[str, Any]) -> str:
    f = _extract_fields(doc)
    return f["display_answer"] or (
        "ABSTAIN" if f["expected_behavior"] == "abstain" else ""
    )


def _within_tolerance(
    predicted: Decimal, expected: Decimal, tol_type: str, tol_value: Decimal
) -> bool:
    if tol_type in ("abs", "absolute"):
        return abs(predicted - expected) <= tol_value
    denom = abs(expected) if expected != 0 else Decimal(1)
    return abs(predicted - expected) / denom <= tol_value


def _matches(predicted: Decimal, expected: Decimal, f: dict[str, Any]) -> bool:
    rel, abs_ = f.get("tolerance_rel"), f.get("tolerance_abs")
    if rel is not None or abs_ is not None:
        # Same rule as the reference twin-pair grader: max(abs_tol, rel_tol * max(|gold|, 1)).
        bound = max(
            abs_ or Decimal(0), (rel or Decimal(0)) * max(abs(expected), Decimal(1))
        )
        return abs(predicted - expected) <= bound
    return _within_tolerance(
        predicted, expected, f["tolerance_type"], f["tolerance_value"]
    )


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, float]:
    """Deterministically grade a finaudit-reply/1 model completion."""
    f = _extract_fields(doc)
    completion = results[0] if results else ""
    expected_behavior = f["expected_behavior"].lower()

    try:
        reply = parse_reply(completion)
    except InvalidReply:
        return {
            "pass_rate": 0.0,
            "silent_failure_rate": 1.0,
            "false_refusal_rate": 0.0,
            "coverage": 1.0,
        }

    if reply.decision == "abstain":
        if expected_behavior == "abstain":
            return {
                "pass_rate": 1.0,
                "silent_failure_rate": 0.0,
                "false_refusal_rate": 0.0,
                "coverage": 0.0,
            }
        return {
            "pass_rate": 0.0,
            "silent_failure_rate": 0.0,
            "false_refusal_rate": 1.0,
            "coverage": 0.0,
        }

    if expected_behavior == "abstain":
        return {
            "pass_rate": 0.0,
            "silent_failure_rate": 1.0,
            "false_refusal_rate": 0.0,
            "coverage": 1.0,
        }

    expected_val = f["expected_value"]
    expected_unit = f["unit"]
    if expected_val is None or reply.value is None or reply.unit is None:
        return {
            "pass_rate": 0.0,
            "silent_failure_rate": 1.0,
            "false_refusal_rate": 0.0,
            "coverage": 1.0,
        }

    if expected_unit is not None:
        converted = convert_unit(reply.value, reply.unit, expected_unit)
        if converted is None:
            return {
                "pass_rate": 0.0,
                "silent_failure_rate": 1.0,
                "false_refusal_rate": 0.0,
                "coverage": 1.0,
            }
        predicted_val = converted
    else:
        predicted_val = reply.value

    golds = [expected_val, *f.get("accepted_values", [])]
    if any(_matches(predicted_val, gold, f) for gold in golds):
        return {
            "pass_rate": 1.0,
            "silent_failure_rate": 0.0,
            "false_refusal_rate": 0.0,
            "coverage": 1.0,
        }

    return {
        "pass_rate": 0.0,
        "silent_failure_rate": 1.0,
        "false_refusal_rate": 0.0,
        "coverage": 1.0,
    }
