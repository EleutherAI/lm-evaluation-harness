"""Perplexity tasks must be usable without downloading generation metrics."""

import sys
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


TASKS = Path(__file__).parents[1] / "lm_eval" / "tasks"
ANSWER = "café au lait"


@pytest.mark.parametrize(
    "folder, task, doc",
    [
        ("meddialog", "meddialog_raw", {"utterances": {"utterance": ["Q", ANSWER]}}),
        ("meddialog", "meddialog_qsumm", {"tgt": ANSWER}),
        ("medtext", "medtext", {"Completion": ANSWER}),
        ("mts_dialog", "mts_dialog", {"section_text": ANSWER}),
        ("olaph", "olaph", {"Free_form_answer": ANSWER}),
        (
            "mimic_repsum",
            "mimic_repsum",
            {"extractive_notes_summ": "IMPRESSION café au lait"},
        ),
    ],
)
def test_perplexity_without_generation_metrics(
    tmp_path, monkeypatch, folder, task, doc
):
    task_dir = copytree(TASKS / folder, tmp_path / folder)
    expected = "IMPRESSION " + ANSWER if folder == "mimic_repsum" else ANSWER
    monkeypatch.setitem(sys.modules, "radgraph", None)
    with patch("evaluate.load", side_effect=AssertionError("unexpected metric load")):
        cfg = load_yaml(task_dir / f"{task}_perplexity.yaml")
        assert cfg["doc_to_target"](doc) == expected
        counts = cfg["process_results"](doc, [-4.0])
        assert counts["word_perplexity"] == (-4.0, len(expected.split()))
        assert counts["byte_perplexity"] == (-4.0, len(expected.encode()))
        assert counts["bits_per_byte"] == counts["byte_perplexity"]


def test_generation_loads_metrics_once(monkeypatch):
    from unittest.mock import Mock, call

    from lm_eval.tasks import _medical_generation as generation
    from lm_eval.tasks.mimic_repsum import utils

    scores = {
        "bleu": {"bleu": 0.1},
        "rouge": {"rouge1": 0.2, "rouge2": 0.3, "rougeL": 0.4},
        "bertscore": {"f1": [0.5]},
        "bleurt": {"scores": [0.6]},
    }
    radgraph = Mock()
    radgraph.F1RadGraph.return_value.return_value = (0.7, None, None, None)
    monkeypatch.setitem(sys.modules, "radgraph", radgraph)
    doc = {"extractive_notes_summ": "IMPRESSION " + ANSWER}
    generation._generation_metrics.cache_clear()
    utils._radgraph.cache_clear()
    try:
        with patch("evaluate.load") as load:
            load.side_effect = lambda name, *a, **kw: Mock(
                compute=Mock(return_value=scores[name])
            )
            for _ in range(2):
                assert utils.process_results(doc, [ANSWER]) == {
                    "bleu": 0.1,
                    "rouge1": 0.2,
                    "rouge2": 0.3,
                    "rougeL": 0.4,
                    "bert_score": 0.5,
                    "bleurt": 0.6,
                    "F1-Radgraph": 0.7,
                }
            assert load.call_args_list == [
                call("bleu"),
                call("rouge"),
                call("bertscore"),
                call("bleurt", "bleurt-base-512", module_type="metric"),
            ]
            radgraph.F1RadGraph.assert_called_once_with(reward_level="partial")
    finally:
        generation._generation_metrics.cache_clear()
        utils._radgraph.cache_clear()
