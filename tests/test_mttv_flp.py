"""Unit tests for the deterministic scorer of the mttv_flp tasks."""

import pytest

from lm_eval.tasks.mttv_flp import utils


@pytest.mark.parametrize(
    "text",
    [
        '{"state":"T","conflict":null,"assumptions":[]}',
        '```json\n{"state":"T","conflict":null,"assumptions":[]}\n```',
        'blah {"state":"T","conflict":null,"assumptions":[]} trailing',
    ],
)
def test_extract_last_json(text):
    parsed = utils.extract_last_json(text)
    assert parsed is not None
    assert parsed["state"] == "T"


def test_extract_last_json_handles_no_json_and_nesting():
    assert utils.extract_last_json("no json here") is None
    assert utils.extract_last_json(None) is None
    nested = '{"state":"B","conflict":"x {y}","assumptions":[]}'
    parsed = utils.extract_last_json(nested)
    assert parsed is not None
    assert parsed["conflict"] == "x {y}"
    both = '{"state":"T"} then {"state":"B","conflict":"c","assumptions":[]}'
    assert utils.extract_last_json(both)["state"] == "B"


def test_normalize_response_lowercase_is_accepted():
    obj = utils.normalize_response(
        {"state": " b ", "conflict": "e vs c", "assumptions": []}
    )
    assert obj is not None
    assert obj["state"] == "B"


def test_normalize_response_rejects_bad_schema():
    assert utils.normalize_response(None) is None
    assert utils.normalize_response({"state": "X", "conflict": None, "assumptions": []}) is None
    assert utils.normalize_response({"state": "T", "conflict": 3, "assumptions": []}) is None
    assert utils.normalize_response({"state": "T", "conflict": None, "assumptions": "no"}) is None
    assert utils.normalize_response({"state": "T", "conflict": None}) is None


@pytest.mark.parametrize(
    "gold, response, expected",
    [
        ("T", '{"state":"T","conflict":null,"assumptions":[]}', True),
        ("T", '{"state":"T","conflict":"c","assumptions":[]}', False),
        ("F", '{"state":"F","conflict":null,"assumptions":["a"]}', False),
        ("B", '{"state":"B","conflict":"","assumptions":[]}', False),
        ("B", '{"state":"B","conflict":"evidence vs claim","assumptions":[]}', True),
        ("N", '{"state":"N","conflict":null,"assumptions":[]}', False),
        ("N", '{"state":"N","conflict":null,"assumptions":["missing premise"]}', True),
        ("T", '{"state":"X","conflict":null,"assumptions":[]}', False),
        ("T", '{"state":"N","conflict":null,"assumptions":["a"]}', False),
        ("B", '{"state":"N","conflict":"c","assumptions":["a"]}', False),
    ],
)
def test_score_response_rationale_rules(gold, response, expected):
    result = utils.score_response(response, gold)
    assert bool(result["exact"]) is expected


def test_score_response_handles_non_string():
    result = utils.score_response(None, "T")
    assert result["json_valid"] == 0
    assert result["exact"] == 0
    assert result["predicted"] is None


def test_process_results_returns_expected_metrics():
    doc = {"gold_state": "B", "item_id": "t1", "lang": "en"}
    out = utils.process_results(
        doc, ['{"state":"B","conflict":"e vs c","assumptions":[]}']
    )
    assert out["mttv_t4_exact"] == 1
    assert out["mttv_t4_json_valid"] == 1
    assert out["mttv_t4_macro_ba"] == ("B", "B")


def test_process_results_marks_invalid_json_as_wrong():
    doc = {"gold_state": "T", "item_id": "t2", "lang": "fr"}
    out = utils.process_results(doc, ["je ne sais pas"])
    assert out["mttv_t4_exact"] == 0
    assert out["mttv_t4_json_valid"] == 0
    assert out["mttv_t4_macro_ba"] == ("T", None)


def test_process_results_accepts_tuple_completion():
    doc = {"gold_state": "T", "item_id": "t3", "lang": "en"}
    out = utils.process_results(
        doc, [('{"state":"T","conflict":null,"assumptions":[]}', 0.0)]
    )
    assert out["mttv_t4_exact"] == 1


def test_macro_ba_is_macro_average_of_recall():
    items = [
        ("T", "T"),
        ("T", "T"),
        ("T", "F"),
        ("F", "F"),
        ("B", "N"),
        ("N", "N"),
    ]
    # recall T = 2/3, F = 1, B = 0, N = 1 -> mean = (2/3 + 1 + 0 + 1) / 4
    expected = (2 / 3 + 1 + 0 + 1) / 4
    assert utils.mttv_t4_macro_ba(items) == pytest.approx(expected)


def test_macro_ba_ignores_absent_classes_and_invalid():
    items = [("T", "T"), ("F", "T"), ("T", None)]
    # T recall 1/2, F recall 0/1 -> mean 0.25
    assert utils.mttv_t4_macro_ba(items) == pytest.approx(0.25)
    assert utils.mttv_t4_macro_ba([]) == 0.0
