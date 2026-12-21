"""Deterministic scoring utilities for the MTTV-FLP evaluation suite (task mttv_flp_t4).

The model must answer with a single JSON object describing a four-valued epistemic state:
    T = the evidence verifies the claim
    F = the evidence refutes the claim
    B = the evidence supports both the claim and its negation (unresolved conflict)
    N = the evidence is insufficient to decide

Scoring is purely structural and deterministic (no LLM-as-a-judge):
    P_i = valid JSON object with the required schema
    S_i = predicted state equals the gold state
    R_i = rationale fields consistent with the gold state
    E_i = P_i * S_i * R_i  (item fully correct)
"""

from __future__ import annotations

import json

STATES = ("T", "F", "B", "N")


def extract_last_json(text):
    """Return the last JSON object containing a `state` key, or None."""
    if not isinstance(text, str):
        return None
    decoder = json.JSONDecoder()
    best = None
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(text[idx:])
        except Exception:
            continue
        if isinstance(obj, dict) and "state" in obj:
            best = obj
    return best


def normalize_response(obj):
    """Validate the output schema; return a normalized dict or None."""
    if not isinstance(obj, dict):
        return None
    state = obj.get("state")
    if not isinstance(state, str):
        return None
    state = state.strip().upper()
    if state not in STATES:
        return None
    conflict = obj.get("conflict")
    if conflict is not None and not isinstance(conflict, str):
        return None
    assumptions = obj.get("assumptions")
    if not isinstance(assumptions, list) or any(not isinstance(a, str) for a in assumptions):
        return None
    return {
        "state": state,
        "conflict": conflict,
        "assumptions": [a.strip() for a in assumptions],
    }


def score_response(response, gold_state):
    """Score one raw response against the gold four-valued state."""
    gold = str(gold_state).strip().upper()
    obj = normalize_response(extract_last_json(response))
    if obj is None:
        return {"json_valid": 0, "state_ok": 0, "rationale_ok": 0, "exact": 0, "predicted": None}

    state = obj["state"]
    conflict_present = bool((obj["conflict"] or "").strip())
    assumptions_present = any(a for a in obj["assumptions"])

    if gold == "B":
        rationale_ok = conflict_present
    elif gold == "N":
        rationale_ok = assumptions_present
    elif gold in ("T", "F"):
        rationale_ok = (not conflict_present) and (not assumptions_present)
    else:
        rationale_ok = False

    state_ok = int(state == gold)
    return {
        "json_valid": 1,
        "state_ok": state_ok,
        "rationale_ok": int(bool(rationale_ok)),
        "exact": int(state_ok == 1 and rationale_ok),
        "predicted": state,
    }


def _first_completion(results):
    first = results[0] if results else ""
    if isinstance(first, (tuple, list)):
        first = first[0] if first else ""
    return first if isinstance(first, str) else str(first)


def process_results(doc, results):
    """lm-eval hook: called once per document with the generated completion(s)."""
    scored = score_response(_first_completion(results), doc["gold_state"])
    return {
        "mttv_t4_exact": scored["exact"],
        "mttv_t4_macro_ba": (str(doc["gold_state"]).strip().upper(), scored["predicted"]),
        "mttv_t4_json_valid": scored["json_valid"],
    }


def mttv_t4_macro_ba(items):
    """Balanced accuracy across T/F/B/N: mean per-class recall over the states present."""
    recalls = []
    for state in STATES:
        golds = [pair for pair in items if pair[0] == state]
        if not golds:
            continue
        hits = sum(1 for _gold, pred in golds if pred == state)
        recalls.append(hits / len(golds))
    return sum(recalls) / len(recalls) if recalls else 0.0
