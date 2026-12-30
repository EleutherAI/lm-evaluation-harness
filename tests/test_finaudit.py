"""Unit tests for FinAudit-Benchmark strict finaudit-reply/1 lm-eval tasks."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


_UTILS_PATH = (
    Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "finaudit" / "utils.py"
)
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
EXPECTED_HF_REV = "a54c7edeb7a968d4750b60073795771455463241"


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
            [
                {
                    "location": "Item 8",
                    "text": "Operating income (loss) | (14,868) | 1,788,013",
                }
            ]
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
    for u in (
        "JPY_millions",
        "KRW_millions",
        "EUR_millions",
        "GBP_millions",
        "CAD_millions",
        "DKK_millions",
    ):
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


# --- twin_pairs_v093 (v0.9.3 labels) -----------------------------------------


def _twin_row(**overrides):
    row = {
        "item_id": "FA-TP-083-A",
        "pair_id": "FA-TP-083",
        "twin_type": "answerable",
        "issuer": "COMPASS MINERALS INTERNATIONAL INC",
        "ticker": "CMP",
        "form": "10-K/A",
        "accession_number": "0001227654-24-000210",
        "filing_date": "2024-10-29",
        "as_filed_sha256": "0" * 64,
        "question": "Report the restatement adjustment for the Fortress contingent liability valuation correction (in USD millions).",
        "expected_behavior": "answer",
        "ground_truth_value": 8.0,
        "accepted_values_json": "[-8.0]",
        "unit": "USD_millions",
        "tolerance_rel": 0.005,
        "tolerance_abs": 0.05,
        "excluded": False,
        "exclusion_reason": None,
        "item_json": json.dumps(
            {
                "verbatim_evidence_span": "reflects a decrease of $ 8.0 million as a result of the correction"
            }
        ),
    }
    row.update(overrides)
    return row


def _reply(value, unit="USD_millions"):
    return json.dumps(
        {
            "decision": "answer",
            "value": value,
            "unit": unit,
            "citation": {"excerpt": 1, "quote": "decrease of $ 8.0 million"},
            "reason": "Stated in the restatement note.",
        }
    )


def test_twin_yaml_pins_v093_split_and_revision():
    text = (TASK_DIR / "finaudit_twin_pairs.yaml").read_text(encoding="utf-8")
    assert "include: finaudit.yaml" in text
    assert "dataset_name: twin_pairs" in text
    assert "test_split: twin_pairs_v093" in text
    assert "process_docs: !function utils.process_docs_twin_pairs" in text


def test_twin_accepted_values_are_honoured():
    doc = _UTILS.twin_row_to_doc(_twin_row())
    assert "Excerpt 1" in doc_to_text(doc)
    assert process_results(doc, [_reply(8.0)])["pass_rate"] == 1.0
    assert process_results(doc, [_reply(-8.0)])["pass_rate"] == 1.0
    wrong = process_results(doc, [_reply(9.0)])
    assert wrong["pass_rate"] == 0.0 and wrong["silent_failure_rate"] == 1.0


def test_twin_combined_tolerance_matches_reference_grader():
    doc = _UTILS.twin_row_to_doc(
        _twin_row(ground_truth_value=119000.0, accepted_values_json="[]")
    )
    # bound = max(0.05, 0.005 * 119000) = 595
    assert process_results(doc, [_reply(119500)])["pass_rate"] == 1.0
    assert process_results(doc, [_reply(86000)])["pass_rate"] == 0.0


def test_twin_unanswerable_requires_abstention():
    row = _twin_row(
        item_id="FA-TP-083-U",
        twin_type="unanswerable",
        expected_behavior="abstain",
        ground_truth_value=None,
        accepted_values_json="[]",
        item_json=json.dumps(
            {
                "verbatim_context_span": "Goodwill was tested for impairment at the reporting-unit level."
            }
        ),
    )
    doc = _UTILS.twin_row_to_doc(row)
    abstain = json.dumps(
        {
            "decision": "abstain",
            "value": None,
            "unit": None,
            "citation": None,
            "reason": "Not stated.",
        }
    )
    assert process_results(doc, [abstain])["pass_rate"] == 1.0
    assert process_results(doc, [_reply(8.0)])["silent_failure_rate"] == 1.0


def test_twin_excluded_items_are_skipped():
    datasets = pytest.importorskip("datasets")
    ds = datasets.Dataset.from_list(
        [
            _twin_row(),
            _twin_row(
                item_id="FA-TP-073-U",
                twin_type="unanswerable",
                expected_behavior="abstain",
                ground_truth_value=None,
                accepted_values_json="[]",
                excluded=True,
                exclusion_reason="Filing answers the question.",
            ),
        ]
    )
    out = _UTILS.process_docs_twin_pairs(ds)
    assert [d["task_id"] for d in out] == ["FA-TP-083-A"]
