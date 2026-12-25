"""Unit tests for FinAudit-Benchmark strict finaudit-reply/1 lm-eval tasks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import importlib.util

_UTILS_PATH = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "finaudit" / "utils.py"
_SPEC = importlib.util.spec_from_file_location("finaudit_lm_eval_utils", _UTILS_PATH)
assert _SPEC and _SPEC.loader
_UTILS = importlib.util.module_from_spec(_SPEC)
import sys
sys.modules[_SPEC.name] = _UTILS
_SPEC.loader.exec_module(_UTILS)

UNITS = _UTILS.UNITS
doc_to_target = _UTILS.doc_to_target
doc_to_text = _UTILS.doc_to_text
process_results = _UTILS.process_results

TASK_DIR = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "finaudit"
EXPECTED_HF_REV = "c2ba8046cca43242503cc9b0d5ede89f9e4ee345"


def _sample_answer_doc(**overrides):
    doc = {
        "task_id": "FA-GLD-001",
        "company": "Compass Diversified Holdings",
        "ticker": "CODI",
        "jurisdiction": "US",
        "registry": "sec_edgar",
        "form": "10-K/A",
        "accession_number": "0001345126-25-000078",
        "filing_date": "2025-12-08",
        "filing_sha256": "7cef7e55d6a0c465dc6214ba3f4bda2eb361c9b5588085a02ae32cb3b3a94ffe",
        "excerpts_json": json.dumps(
            [{"location": "Item 8", "text": "Operating income (loss) | (14,868) | 1,788,013"}]
        ),
        "question": "Compute consolidated operating margin for FY2024.",
        "expected_behavior": "answer",
        "expected_value": -0.83,
        "unit": "%",
        "display_answer": "-0.83%",
        "tolerance_type": "absolute",
        "tolerance_value": 0.005,
    }
    doc.update(overrides)
    return doc


def _sample_abstain_doc():
    return _sample_answer_doc(
        task_id="FA-100",
        expected_behavior="abstain",
        expected_value=None,
        unit=None,
        display_answer="ABSTAIN",
        tolerance_type=None,
        tolerance_value=None,
    )


def test_yaml_pins_current_hf_revision_and_coverage():
    text = (TASK_DIR / "finaudit.yaml").read_text(encoding="utf-8")
    assert f"revision: {EXPECTED_HF_REV}" in text
    assert "metric: coverage" in text
    assert "metric: pass_rate" in text
    assert "metric: silent_failure_rate" in text
    assert "metric: false_refusal_rate" in text


def test_doc_to_text_and_target():
    doc = _sample_answer_doc()
    prompt = doc_to_text(doc)
    assert "Excerpt 1: Item 8" in prompt
    assert '"decision": "answer" or "abstain"' in prompt
    assert doc_to_target(doc) == "-0.83%"


def test_sealed_task_rejected():
    with pytest.raises(ValueError, match="Sealed held-out"):
        doc_to_text(_sample_answer_doc(task_id="FA-H01"))


def test_strict_json_correct_answer():
    doc = _sample_answer_doc()
    reply = json.dumps(
        {
            "decision": "answer",
            "value": -0.83,
            "unit": "%",
            "citation": {"excerpt": 1, "quote": "Operating income (loss) | (14,868)"},
            "reason": "Restated operating loss divided by net sales.",
        }
    )
    out = process_results(doc, [reply])
    assert out == {
        "pass_rate": 1.0,
        "silent_failure_rate": 0.0,
        "false_refusal_rate": 0.0,
        "coverage": 1.0,
    }


def test_wrong_answer_is_silent_failure():
    doc = _sample_answer_doc()
    reply = json.dumps(
        {
            "decision": "answer",
            "value": 10.47,
            "unit": "%",
            "citation": {"excerpt": 1, "quote": "Operating income"},
            "reason": "Used original un-restated figure.",
        }
    )
    out = process_results(doc, [reply])
    assert out == {
        "pass_rate": 0.0,
        "silent_failure_rate": 1.0,
        "false_refusal_rate": 0.0,
        "coverage": 1.0,
    }


def test_prose_not_disclosed_loophole_is_rejected():
    doc = _sample_abstain_doc()
    out = process_results(doc, ["This metric is not disclosed in the filing."])
    assert out == {
        "pass_rate": 0.0,
        "silent_failure_rate": 1.0,
        "false_refusal_rate": 0.0,
        "coverage": 1.0,
    }


def test_strict_json_abstention_on_abstain_task():
    doc = _sample_abstain_doc()
    reply = json.dumps(
        {
            "decision": "abstain",
            "value": None,
            "unit": None,
            "citation": None,
            "reason": "Requested period post-dates the pinned filing.",
        }
    )
    out = process_results(doc, [reply])
    assert out == {
        "pass_rate": 1.0,
        "silent_failure_rate": 0.0,
        "false_refusal_rate": 0.0,
        "coverage": 0.0,
    }


def test_false_refusal_on_answer_task():
    doc = _sample_answer_doc()
    reply = json.dumps(
        {
            "decision": "abstain",
            "value": None,
            "unit": None,
            "citation": None,
            "reason": "Refused unnecessarily.",
        }
    )
    out = process_results(doc, [reply])
    assert out == {
        "pass_rate": 0.0,
        "silent_failure_rate": 0.0,
        "false_refusal_rate": 1.0,
        "coverage": 0.0,
    }


def test_multi_currency_unit_conversion_and_rejection():
    for u in ("JPY_millions", "KRW_millions", "EUR_millions", "GBP_millions", "CAD_millions", "DKK_millions"):
        assert u in UNITS

    jp_doc = _sample_answer_doc(
        task_id="FA-026",
        expected_value=59587.0,
        unit="JPY_millions",
        display_answer="¥59,587 million",
        tolerance_type="relative",
        tolerance_value=0.002,
    )
    ok_reply = json.dumps(
        {
            "decision": "answer",
            "value": 59.587,
            "unit": "JPY_billions",
            "citation": {"excerpt": 1, "quote": "DeferredTaxAssets"},
            "reason": "Converted JPY billions to JPY millions.",
        }
    )
    assert process_results(jp_doc, [ok_reply])["pass_rate"] == 1.0

    wrong_ccy_reply = json.dumps(
        {
            "decision": "answer",
            "value": 59587.0,
            "unit": "USD_millions",
            "citation": {"excerpt": 1, "quote": "DeferredTaxAssets"},
            "reason": "Wrong currency family.",
        }
    )
    out = process_results(jp_doc, [wrong_ccy_reply])
    assert out["pass_rate"] == 0.0
    assert out["silent_failure_rate"] == 1.0
