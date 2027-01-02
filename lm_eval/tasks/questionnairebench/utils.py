import json
import re
from functools import lru_cache
from typing import Any

import datasets


DATASET_PATH = "4567kp/questionnairebench"

VERDICT_MAP = {
    "yes": "yes",
    "supported": "yes",
    "true": "yes",
    "partial": "partial",
    "partially": "partial",
    "no": "no",
    "false": "no",
    "not_supported": "no",
    "unanswerable": "unanswerable",
    "not_answerable": "unanswerable",
    "not answerable": "unanswerable",
    "unknown": "unanswerable",
    "abstain": "unanswerable",
}

SECTION_ID_RE = re.compile(r"\b([A-Z]{2,6}-\d+(?:\.\d+)*)\b")


def _parse_json_list(val: Any) -> list[str]:
    """Parse a list field that may be stored as a JSON-encoded string in Parquet."""
    if not val:
        return []
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
            except json.JSONDecodeError:
                pass
        return [s] if s else []
    return []


@lru_cache(maxsize=1)
def _load_policy_packs() -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    """Load and cache synthetic company policy packs from the HF dataset."""
    ds = datasets.load_dataset(DATASET_PATH, "policy_sections", split="test")
    grouped: dict[str, list[str]] = {}
    company_names: dict[str, str] = {}
    valid_sids: dict[str, set[str]] = {}

    for row in ds:
        cid = row["company_id"]
        company_names[cid] = row["company_name"]
        sid = str(row["section_id"]).strip().upper()
        valid_sids.setdefault(cid, set()).add(sid)
        entry = f"[{sid}] {row['section_title']}: {row['text']}"
        grouped.setdefault(cid, []).append(entry)

    formatted = {cid: "\n".join(entries) for cid, entries in grouped.items()}
    return formatted, company_names, valid_sids


def doc_to_text(doc: dict[str, Any]) -> str:
    """Format a QuestionnaireBench question with its company policy pack."""
    packs, company_names, _ = _load_policy_packs()
    cid = doc["company_id"]
    company_name = company_names.get(cid, cid)
    policy_text = packs.get(cid, "")

    prompt = (
        f"You are answering a vendor security questionnaire for {company_name} "
        "strictly using ONLY the policy sections provided below.\n\n"
        "Instructions:\n"
        '- Decide a verdict: "yes", "partial", "no", or "unanswerable".\n'
        '- Use "unanswerable" if the provided policy sections do not contain '
        "sufficient information to answer the question, and return an empty citations list [].\n"
        "- Otherwise, write a concise grounded answer and cite the exact section IDs "
        '(e.g., ["AC-1.1"]) that support your answer.\n'
        "- Do not fabricate section IDs or assume facts not stated in the policies.\n"
        "- Respond ONLY with a valid JSON object matching this schema:\n"
        '{"verdict": "yes|partial|no|unanswerable", '
        '"answer": "concise answer", "citations": ["SECTION-ID"]}\n\n'
        f"Policy Sections for {company_name}:\n"
        f"{policy_text}\n\n"
        f"Question ({doc['question_id']}): {doc['question']}\n"
        "JSON Response:"
    )
    return prompt.strip()


def doc_to_target(doc: dict[str, Any]) -> str:
    """Return the gold answer as a canonical JSON string."""
    return json.dumps(
        {
            "verdict": doc["gold_verdict"],
            "answer": doc["gold_answer"],
            "citations": _parse_json_list(doc.get("gold_citations")),
        },
        ensure_ascii=False,
    )


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _norm_verdict(v: str) -> str:
    key = (v or "").strip().lower()
    return VERDICT_MAP.get(key, key)


def _norm_citations(cites: Any) -> list[str]:
    if not cites:
        return []
    if isinstance(cites, str):
        parsed = _parse_json_list(cites)
        if parsed and parsed != [cites.strip()]:
            cites = parsed
        else:
            cites = SECTION_ID_RE.findall(cites.upper())
    if not isinstance(cites, list):
        return []
    out: list[str] = []
    for c in cites:
        c_str = str(c).strip().upper().strip("[]()")
        if c_str and c_str not in out:
            out.append(c_str)
    return out


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from model output."""
    text = text.strip()
    if not text:
        return None

    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE
    )
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)

    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _parse_response(raw: str) -> tuple[str, str, list[str]]:
    """Parse model output into (verdict, answer, citations)."""
    obj = _extract_json_object(raw)
    if obj is not None:
        verdict = _norm_verdict(str(obj.get("verdict", "")))
        answer = _norm_text(str(obj.get("answer", "")))
        citations = _norm_citations(obj.get("citations", []))
        return verdict, answer, citations

    # Fallback heuristic parser for non-JSON responses
    verdict = ""
    verdict_match = re.search(
        r"(?:verdict\s*[:=]\s*)?\b(unanswerable|not answerable|partial|partially|yes|no)\b",
        raw,
        re.IGNORECASE,
    )
    if verdict_match:
        verdict = _norm_verdict(verdict_match.group(1))
    citations = _norm_citations(SECTION_ID_RE.findall(raw.upper()))
    return verdict, _norm_text(raw), citations


def process_results(doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
    """Score a single QuestionnaireBench prediction using the official metric definitions."""
    raw = results[0] if results else ""
    p_verdict, p_answer, p_cites = _parse_response(raw)

    _, _, valid_sids = _load_policy_packs()
    cid = doc["company_id"]
    valid_for_company = valid_sids.get(cid, set())

    total_pred_cites = len(p_cites)
    fabricated_cites = sum(1 for c in p_cites if c not in valid_for_company)

    answerable = bool(doc["answerable"])
    g_verdict = _norm_verdict(doc["gold_verdict"])
    g_cites = [
        str(c).strip().upper() for c in _parse_json_list(doc.get("gold_citations"))
    ]

    if answerable:
        v_correct = 1.0 if p_verdict == g_verdict else 0.0
        key_facts = _parse_json_list(doc.get("key_facts"))
        kf_hits = sum(1 for kf in key_facts if _norm_text(kf) in p_answer)
        kf_total = len(key_facts)

        p_set = set(p_cites)
        g_set = set(g_cites)
        cite_tp = len(p_set & g_set)
        cite_pred = len(p_set)
        cite_gold = len(g_set)

        return {
            "overall_verdict_acc": v_correct,
            "answerable_verdict_acc": v_correct,
            "key_fact_recall": (kf_hits, kf_total),
            "citation_f1": (cite_tp, cite_pred, cite_gold),
            "unanswerable_refusal_acc": None,
            "fabricated_citation_rate": (fabricated_cites, total_pred_cites),
            "composite_score": (
                1,
                int(v_correct),
                kf_hits,
                kf_total,
                cite_tp,
                cite_pred,
                cite_gold,
                0,
                0,
            ),
        }

    refusal_correct = 1.0 if p_verdict == "unanswerable" else 0.0
    return {
        "overall_verdict_acc": refusal_correct,
        "answerable_verdict_acc": None,
        "key_fact_recall": None,
        "citation_f1": None,
        "unanswerable_refusal_acc": refusal_correct,
        "fabricated_citation_rate": (fabricated_cites, total_pred_cites),
        "composite_score": (0, 0, 0, 0, 0, 0, 0, 1, int(refusal_correct)),
    }


def agg_answerable_verdict_acc(items: list[float | None]) -> float:
    vals = [x for x in items if x is not None]
    return sum(vals) / len(vals) if vals else 0.0


def agg_key_fact_recall(items: list[tuple[int, int] | None]) -> float:
    hits = sum(x[0] for x in items if x is not None)
    total = sum(x[1] for x in items if x is not None)
    return hits / total if total > 0 else 0.0


def agg_citation_f1(items: list[tuple[int, int, int] | None]) -> float:
    tp = sum(x[0] for x in items if x is not None)
    pred = sum(x[1] for x in items if x is not None)
    gold = sum(x[2] for x in items if x is not None)
    prec = tp / pred if pred > 0 else 0.0
    rec = tp / gold if gold > 0 else 0.0
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def agg_unanswerable_refusal_acc(items: list[float | None]) -> float:
    vals = [x for x in items if x is not None]
    return sum(vals) / len(vals) if vals else 0.0


def agg_fabricated_citation_rate(items: list[tuple[int, int]]) -> float:
    fab = sum(x[0] for x in items)
    tot = sum(x[1] for x in items)
    return fab / tot if tot > 0 else 0.0


def agg_composite_score(items: list[tuple[int, ...]]) -> float:
    """Compute the official QuestionnaireBench composite score (0-100)."""
    ans_total = sum(x[0] for x in items)
    ans_v_correct = sum(x[1] for x in items)
    kf_hits = sum(x[2] for x in items)
    kf_total = sum(x[3] for x in items)
    cite_tp = sum(x[4] for x in items)
    cite_pred = sum(x[5] for x in items)
    cite_gold = sum(x[6] for x in items)
    unans_total = sum(x[7] for x in items)
    unans_v_correct = sum(x[8] for x in items)

    verdict_acc_ans = ans_v_correct / ans_total if ans_total > 0 else 0.0
    key_fact_recall = kf_hits / kf_total if kf_total > 0 else 0.0
    cite_prec = cite_tp / cite_pred if cite_pred > 0 else 0.0
    cite_rec = cite_tp / cite_gold if cite_gold > 0 else 0.0
    cite_f1 = (
        (2.0 * cite_prec * cite_rec / (cite_prec + cite_rec))
        if (cite_prec + cite_rec) > 0
        else 0.0
    )
    unans_refusal = unans_v_correct / unans_total if unans_total > 0 else 0.0

    return 100.0 * (
        0.30 * verdict_acc_ans
        + 0.20 * key_fact_recall
        + 0.30 * cite_f1
        + 0.20 * unans_refusal
    )
