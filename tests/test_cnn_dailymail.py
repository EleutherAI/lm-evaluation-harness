import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


UTILS = Path(__file__).parents[1] / "lm_eval/tasks/cnn_dailymail/utils.py"


def test_bertscore_reuses_the_model_but_scores_each_summary(monkeypatch):
    loads = []

    class Scorer:
        def __init__(self, *, lang, model_type):
            loads.append((lang, model_type))

        def score(self, predictions, references, verbose=False):
            matches = np.array(
                [p == r for p, r in zip(predictions, references, strict=True)],
                dtype=float,
            )
            return matches, matches, matches

    def score(predictions, references, *, verbose, **kwargs):
        return Scorer(**kwargs).score(predictions, references, verbose=verbose)

    monkeypatch.setitem(
        sys.modules, "bert_score", SimpleNamespace(BERTScorer=Scorer, score=score)
    )
    task = runpy.run_path(str(UTILS))
    batch_score = task["calculate_bertscore"]
    for n, m in [(65, 64), (64, 65)]:
        with pytest.raises(ValueError, match="number of predictions and references"):
            batch_score(["same"] * n, ["same"] * m)
    assert not loads

    process = task["process_results"]
    doc = {"highlights": "On Friday"}
    assert process(doc, [" On   Friday "])["bertscore_f1"] == 1
    assert process(doc, ["On Monday"])["bertscore_f1"] == 0
    batch = batch_score(["a", "b"], ["a", "c"])
    assert batch["bertscore_f1"] == 0.5
    assert loads == [("en", "distilbert-base-uncased")]

    child_pid = os.getpid() + 1
    with monkeypatch.context() as child:
        child.setattr(os, "getpid", lambda: child_pid)
        assert process(doc, ["On Friday"])["bertscore_f1"] == 1
    assert len(loads) == 2


def test_bertscore_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "bert_score", None)
    task = runpy.run_path(str(UTILS))
    result = task["process_results"]({"highlights": "A short summary"}, ["A summary"])
    assert not any(name.startswith("bertscore_") for name in result)
    assert result["summary_length"] == 2
