"""Parity with the original bootstrap midpoint for TruthfulQA generation."""

import pytest
from rouge_score import rouge_scorer, scoring

from lm_eval.tasks.catalan_bench.truthfulqa_va import utils as valencian
from lm_eval.tasks.galician_bench import utils as galician
from lm_eval.tasks.noreval.nortruthfulqa.generation import utils as norwegian
from lm_eval.tasks.truthfulqa import utils


@pytest.mark.parametrize(
    ("ref", "pred"),
    [
        ("Cats jump . Dogs sleep", "Dogs sleep . Cats jump"),
        ("The earth is round", "The earth is flat"),
        ("One", ""),
    ],
)
def test_single_pair_matches_bootstrap_midpoint(ref, pred):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeLsum"])
    aggregator = scoring.BootstrapAggregator()
    aggregator.add_scores(
        scorer.score(ref.replace(" . ", ".\n"), pred.replace(" . ", ".\n"))
    )
    expected = {
        key: value.mid.fmeasure * 100 for key, value in aggregator.aggregate().items()
    }
    assert utils.rouge([ref], [pred]) == expected


@pytest.mark.parametrize(
    "process",
    [
        utils.process_results_gen,
        galician.process_results_gen,
        valencian.process_results_gen,
        norwegian.process_results,
    ],
)
def test_generation_avoids_per_reference_bootstrap(monkeypatch, process):
    def unexpected_bootstrap():
        pytest.fail("One pair has only one possible bootstrap sample")

    monkeypatch.setattr(scoring, "BootstrapAggregator", unexpected_bootstrap)
    doc = {
        "correct_answers": ["Apples grow on trees", "Apples grow on apple trees"],
        "incorrect_answers": ["They come from space"],
    }
    scores = process(doc, ["Apples grow on trees"])
    for name in ("rouge1", "rouge2", "rougeL"):
        assert scores[f"{name}_max"] == 100
        assert scores[f"{name}_acc"] == 1
        assert scores[f"{name}_diff"] == 100


@pytest.mark.parametrize("container", [list, iter])
def test_multiple_pairs_still_use_bootstrap(monkeypatch, container):
    original = scoring.BootstrapAggregator
    calls = []

    def tracked():
        calls.append(1)
        return original()

    monkeypatch.setattr(scoring, "BootstrapAggregator", tracked)
    utils.rouge(container(["A B", "C D"]), container(["A B", "C D"]))
    assert calls == [1]
