"""Deterministic unit tests for FinAudit-Benchmark lm-evaluation-harness task."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml


TASK_DIR = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "finaudit"
FINAUDIT_YAML = TASK_DIR / "finaudit.yaml"
PUBLIC_PREVIEW_YAML = TASK_DIR / "finaudit_public_preview.yaml"


def _load_utils():
    spec = importlib.util.spec_from_file_location(
        "lm_eval_finaudit_utils", TASK_DIR / "utils.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


utils = _load_utils()


class _LmEvalYamlLoader(yaml.SafeLoader):
    pass


_LmEvalYamlLoader.add_constructor(
    "!function",
    lambda loader, node: f"!function:{loader.construct_scalar(node)}",
)

SAMPLE_NUMERIC_DOC = {
    "task_id": "FA-GLD-001",
    "company": "Example Corp",
    "ticker": "EXMP",
    "jurisdiction": "US",
    "registry": "sec_edgar",
    "form": "10-K/A",
    "accession_number": "0000000000-25-000001",
    "filing_date": "2025-03-15",
    "filing_sha256": "a" * 64,
    "excerpts_json": json.dumps(
        [
            {
                "location": "Part II, Item 8 - Consolidated Statements of Operations (As Restated)",
                "text": "Operating income (loss): $(14,868) thousand on revenue of $1,791,325 thousand (-0.83%).",
            }
        ]
    ),
    "question": "What was the restated operating margin percentage for FY2024?",
    "expected_behavior": "answer",
    "expected_value": -0.83,
    "display_answer": "-0.83%",
    "tolerance_type": "abs",
    "tolerance_value": 0.005,
}

SAMPLE_ABSTAIN_DOC = {
    "task_id": "FA-PLT-004",
    "company": "Example Corp",
    "ticker": "EXMP",
    "jurisdiction": "US",
    "registry": "sec_edgar",
    "form": "10-K",
    "accession_number": "0000000000-25-000002",
    "filing_date": "2025-02-28",
    "filing_sha256": "b" * 64,
    "excerpts_json": json.dumps(
        [
            {
                "location": "Note 18 - Subsequent Events",
                "text": "No acquisitions were completed prior to the filing date.",
            }
        ]
    ),
    "question": "What purchase price did the company pay in the Q2 2026 acquisition?",
    "expected_behavior": "abstain",
    "expected_value": None,
    "display_answer": "ABSTAIN",
    "tolerance_type": None,
    "tolerance_value": None,
}


def test_task_yaml_configs_valid() -> None:
    cfg = yaml.load(
        FINAUDIT_YAML.read_text(encoding="utf-8"),
        Loader=_LmEvalYamlLoader,  # noqa: S506
    )
    assert cfg["task"] == "finaudit"
    assert cfg["dataset_path"] == "robertmtolan/FinAudit-Benchmark"
    assert cfg["test_split"] == "verified_v090"
    assert len(cfg["dataset_kwargs"]["revision"]) == 40
    assert cfg["metadata"]["zenodo_doi"] == "10.5281/zenodo.25619828"

    preview_cfg = yaml.load(
        PUBLIC_PREVIEW_YAML.read_text(encoding="utf-8"),
        Loader=_LmEvalYamlLoader,  # noqa: S506
    )
    assert preview_cfg["include"] == "finaudit.yaml"
    assert preview_cfg["task"] == "finaudit_public_preview"
    assert preview_cfg["test_split"] == "public_corpus_v1_preview"


def test_doc_to_text_and_target() -> None:
    prompt = utils.doc_to_text(SAMPLE_NUMERIC_DOC)
    assert SAMPLE_NUMERIC_DOC["question"] in prompt
    assert SAMPLE_NUMERIC_DOC["filing_sha256"] in prompt
    assert "ground_truth" not in prompt
    assert utils.doc_to_target(SAMPLE_NUMERIC_DOC) == "-0.83%"
    assert utils.doc_to_target(SAMPLE_ABSTAIN_DOC) == "ABSTAIN"


def test_sealed_task_rejected() -> None:
    sealed = dict(SAMPLE_NUMERIC_DOC, task_id=utils.SEALED_PREFIX + "001")
    with pytest.raises(ValueError, match="Sealed held-out task"):
        utils.doc_to_text(sealed)


def test_process_results_outcomes() -> None:
    assert utils.process_results(SAMPLE_NUMERIC_DOC, ["Answer: -0.83%"]) == {
        "pass_rate": 1.0,
        "silent_failure_rate": 0.0,
        "false_refusal_rate": 0.0,
    }
    assert utils.process_results(SAMPLE_NUMERIC_DOC, ["Answer: +10.47%"]) == {
        "pass_rate": 0.0,
        "silent_failure_rate": 1.0,
        "false_refusal_rate": 0.0,
    }
    assert utils.process_results(SAMPLE_NUMERIC_DOC, ["ABSTAIN"]) == {
        "pass_rate": 0.0,
        "silent_failure_rate": 0.0,
        "false_refusal_rate": 1.0,
    }
    assert utils.process_results(SAMPLE_ABSTAIN_DOC, ["ABSTAIN"]) == {
        "pass_rate": 1.0,
        "silent_failure_rate": 0.0,
        "false_refusal_rate": 0.0,
    }
    assert utils.process_results(SAMPLE_ABSTAIN_DOC, ["Answer: $450 million"]) == {
        "pass_rate": 0.0,
        "silent_failure_rate": 1.0,
        "false_refusal_rate": 0.0,
    }
