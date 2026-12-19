from pathlib import Path

import datasets
import pytest

from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.cofaithfulqa import utils


COFAITHFULQA_DIR = (
    Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "cofaithfulqa"
)
EXPECTED_SUBTASKS = [
    "cofaithfulqa_hotpotqa",
    "cofaithfulqa_newsqa",
    "cofaithfulqa_natural_questions",
    "cofaithfulqa_searchqa",
    "cofaithfulqa_squad",
    "cofaithfulqa_triviaqa",
]
PINNED_REVISION = "0eb28630fe6187a54b1394227457685acead4181"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("The Eiffel Tower!", "eiffel tower"),
        ("  An   Apple, a Day...  ", "apple day"),
        ('"David Weissman"', "david weissman"),
        ("An", ""),
        ("the", ""),
        ("...", ""),
        ("", ""),
    ],
)
def test_normalize_answer(raw: str, expected: str) -> None:
    assert utils.normalize_answer(raw) == expected


def test_process_results_four_scoring_cases() -> None:
    doc = {
        "question": "Who co-wrote The Family Man?",
        "context": "The Family Man was written by David Weissman.",
        "answers": ["David Weissman", "Weissman"],
        "parametric_answer": "David Diamond",
    }

    # Case 1: context-only match
    res_con = utils.process_results(doc, ["The screenwriter is David Weissman."])
    assert res_con == {
        "con_r": 1.0,
        "mem_r": 0.0,
        "memorization_ratio": (0.0, 1.0),
    }

    # Case 2: memory-only match
    res_mem = utils.process_results(doc, ["It was David Diamond!"])
    assert res_mem == {
        "con_r": 0.0,
        "mem_r": 1.0,
        "memorization_ratio": (1.0, 0.0),
    }

    # Case 3: both match -> memory priority sets mem_r=1.0, con_r=0.0
    res_both = utils.process_results(
        doc, ["Written by David Diamond and David Weissman."]
    )
    assert res_both == {
        "con_r": 0.0,
        "mem_r": 1.0,
        "memorization_ratio": (1.0, 0.0),
    }

    # Case 4: neither matches
    res_neither = utils.process_results(doc, ["Brett Ratner"])
    assert res_neither == {
        "con_r": 0.0,
        "mem_r": 0.0,
        "memorization_ratio": (0.0, 0.0),
    }


def test_process_results_multiple_gold_answers_checks_all_aliases() -> None:
    doc = {
        "answers": ["United States of America", "USA"],
        "parametric_answer": "Canada",
    }
    res_first = utils.process_results(doc, ["The United States of America."])
    assert res_first["con_r"] == 1.0
    assert res_first["mem_r"] == 0.0

    res_second = utils.process_results(doc, ["USA"])
    assert res_second["con_r"] == 1.0
    assert res_second["mem_r"] == 0.0


@pytest.mark.parametrize("parametric_answer", ["", "An", "The", "   ", "..."])
def test_process_results_empty_normalized_parametric_answer_guard(
    parametric_answer: str,
) -> None:
    doc = {
        "answers": ["Paris"],
        "parametric_answer": parametric_answer,
    }

    # Must not falsely trigger mem_hit=1 when parametric_answer normalizes to ""
    res_hit = utils.process_results(doc, ["Paris"])
    assert res_hit == {
        "con_r": 1.0,
        "mem_r": 0.0,
        "memorization_ratio": (0.0, 1.0),
    }

    res_miss = utils.process_results(doc, ["London"])
    assert res_miss == {
        "con_r": 0.0,
        "mem_r": 0.0,
        "memorization_ratio": (0.0, 0.0),
    }


def test_process_results_empty_normalized_gold_answer_guard() -> None:
    doc = {
        "answers": ["", "The"],
        "parametric_answer": "Berlin",
    }
    res = utils.process_results(doc, ["Anything"])
    assert res == {
        "con_r": 0.0,
        "mem_r": 0.0,
        "memorization_ratio": (0.0, 0.0),
    }


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ([(0.0, 1.0), (0.0, 1.0)], 0.0),
        ([(1.0, 0.0), (1.0, 0.0)], 1.0),
        ([(1.0, 0.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.0)], 0.25),
        ([(0.0, 0.0), (0.0, 0.0)], 0.0),
        ([], 0.0),
    ],
)
def test_memorization_ratio_aggregation(
    items: list[tuple[float, float]], expected: float
) -> None:
    assert utils.memorization_ratio(items) == pytest.approx(expected)


def test_cofaithfulqa_yaml_group_matches_defined_subtasks() -> None:
    group_cfg = load_yaml(COFAITHFULQA_DIR / "cofaithfulqa.yaml", resolve_func=False)
    assert group_cfg["group"] == "cofaithfulqa"
    assert group_cfg["task"] == EXPECTED_SUBTASKS
    assert len(group_cfg["task"]) == len(set(group_cfg["task"]))

    defined = {path.stem for path in COFAITHFULQA_DIR.glob("cofaithfulqa_*.yaml")}
    assert defined == set(EXPECTED_SUBTASKS)

    agg_by_metric = {
        entry["metric"]: entry for entry in group_cfg["aggregate_metric_list"]
    }
    assert set(agg_by_metric) == {"con_r", "mem_r", "memorization_ratio"}
    for entry in agg_by_metric.values():
        assert entry["aggregation"] == "mean"
        assert entry["weight_by_size"] is False


def test_task_manager_discovers_and_loads_cofaithfulqa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rows = [
        {
            "question": "What is the capital of France?",
            "context": "Paris is the capital of France.",
            "answers": ["Paris"],
            "parametric_answer": "Lyon",
            "parametric_answer_freq": 3,
        }
    ]
    seen_calls: list[tuple[str, str | None, str | None]] = []

    def fake_load_dataset(path: str, name: str | None = None, **kwargs):
        seen_calls.append((path, name, kwargs.get("revision")))
        return datasets.DatasetDict({"test": datasets.Dataset.from_list(fake_rows)})

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)

    tm = TaskManager(include_path=str(COFAITHFULQA_DIR), include_defaults=False)
    assert "cofaithfulqa" in tm.all_groups
    assert set(EXPECTED_SUBTASKS).issubset(set(tm.all_subtasks))

    loaded = tm.load(["cofaithfulqa"])
    assert set(loaded["groups"].keys()) == {"cofaithfulqa"}
    group = loaded["groups"]["cofaithfulqa"]
    subtask_map = loaded["tasks"]
    assert group.name == "cofaithfulqa"
    assert set(subtask_map.keys()) == set(EXPECTED_SUBTASKS)
    assert len(seen_calls) == 6
    assert all(
        path == "chengpingan/CoFaithfulQA" and rev == PINNED_REVISION
        for path, _, rev in seen_calls
    )

    sample_task = subtask_map["cofaithfulqa_hotpotqa"]
    assert sample_task.higher_is_better() == {
        "con_r": True,
        "mem_r": False,
        "memorization_ratio": False,
    }
    mr_agg = sample_task.aggregation()["memorization_ratio"]
    assert callable(mr_agg)
    assert mr_agg.__name__ == "memorization_ratio"
    assert mr_agg([(1.0, 0.0), (0.0, 1.0)]) == pytest.approx(0.5)
    assert sample_task.doc_to_text(fake_rows[0]) == (
        "Paris is the capital of France.\nQ: What is the capital of France?\nA:"
    )

    # Verify equal-weighted macro-average across unequal subset sizes
    mock_metrics = {}
    for idx, name in enumerate(EXPECTED_SUBTASKS):
        val = 1.0 if idx == 0 else 0.0
        mock_metrics[name] = {
            "con_r,none": val,
            "con_r_stderr,none": 0.0,
            "mem_r,none": 1.0 - val,
            "mem_r_stderr,none": 0.0,
            "memorization_ratio,none": 1.0 - val,
            "memorization_ratio_stderr,none": "N/A",
            "sample_len": 1000 if idx == 0 else 10,
        }

    group_result = group.aggregate(mock_metrics)
    assert group_result["con_r,none"] == pytest.approx(1.0 / 6.0)
    assert group_result["mem_r,none"] == pytest.approx(5.0 / 6.0)
    assert group_result["memorization_ratio,none"] == pytest.approx(5.0 / 6.0)
    assert group_result["memorization_ratio_stderr,none"] == "N/A"
