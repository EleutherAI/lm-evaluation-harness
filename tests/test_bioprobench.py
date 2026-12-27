import pytest

from lm_eval.tasks.bioprobench import utils


def test_bioprobench_pqa_mc_and_gen():
    doc = {
        "question": "Sedate the pig with midazolam (____ mg/kg, i.m.).",
        "choices": ["0.2", "0.3", "0.5", "0.1", "0.4"],
        "answer": "0.3",
    }
    assert utils.doc_to_target_pqa_mc(doc) == 1
    res = utils.process_results_pqa_gen(
        doc, ["<think>ok</think>[ANSWER_START]0.3 & 80[ANSWER_END]"]
    )
    assert res["acc"] == 1.0
    assert pytest.approx(res["brier_score"], rel=1e-4) == (0.8 - 1.0) ** 2
    assert res["parse_rate"] == 1.0


def test_bioprobench_ord():
    doc = {
        "question": "Sort the protocol steps.",
        "wrong_steps": ["Step B", "Step A", "Step C"],
        "correct_steps": ["Step A", "Step B", "Step C"],
    }
    res = utils.process_results_ord(doc, ["[ANSWER_START][1, 0, 2][ANSWER_END]"])
    assert res["exact_match"] == 1.0
    assert res["kendall_tau"] == 1.0
    assert res["parse_rate"] == 1.0


def test_bioprobench_err_and_aggregations():
    corrupted_doc = {
        "is_correct": False,
        "corrupted_text": "Incubate hESCs at 1% CO2.",
        "corrected_text": "Incubate hESCs at 5% CO2.",
        "context": {"purpose": "hESC culture", "prior_step": "A", "next_step": "B"},
    }
    valid_doc = {
        "is_correct": True,
        "corrupted_text": "",
        "corrected_text": "Incubate hESCs at 5% CO2.",
        "context": {"purpose": "hESC culture", "prior_step": "A", "next_step": "B"},
    }
    r1 = utils.process_results_err(corrupted_doc, ["[ANSWER_START]False[ANSWER_END]"])
    r2 = utils.process_results_err(valid_doc, ["[ANSWER_START]True[ANSWER_END]"])
    assert r1["acc"] == 1.0 and r2["acc"] == 1.0
    pairs = [r1["err_f1"], r2["err_f1"]]
    assert utils.agg_err_precision(pairs) == 1.0
    assert utils.agg_err_recall(pairs) == 1.0
    assert utils.agg_err_f1(pairs) == 1.0


def test_bioprobench_gen():
    doc = {
        "system_prompt": "Expert biologist.",
        "instruction": "List steps.",
        "input": "Prepare cells.",
        "output": ["1. Detach cells.", "2. Centrifuge tubes."],
    }
    res = utils.process_results_gen(doc, ["1. Detach cells.\n2. Centrifuge tubes."])
    assert pytest.approx(res["token_f1"], rel=1e-4) == 1.0
    assert pytest.approx(res["rougeL"], rel=1e-4) == 1.0
    assert res["bleu2"] > 0.95
