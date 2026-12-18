import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
from datasets import Dataset

from lm_eval.api.instance import Instance
from lm_eval.api.task import ConfigurableTask
from lm_eval.filters.extraction import MultiChoiceRegexFilter
from lm_eval.filters.selection import MajorityVoteFilter, TakeFirstFilter, TakeKFilter
from lm_eval.filters.transformation import SPANFilter
from lm_eval.tasks import TaskManager
from lm_eval.tasks._index import TaskIndex


def test_multi_choice_regex_all_empty_capture_groups_falls_back_to_choice_text():
    filt = MultiChoiceRegexFilter(
        regex_pattern=r"()()",
        ignore_case=True,
        ignore_punctuation=True,
    )

    resps = [["alpha"]]
    docs = [{"choices": ["alpha", "beta"]}]

    assert filt.apply(resps, docs) == [["(A)"]]


def test_multi_choice_regex_all_empty_capture_groups_falls_back_to_bare_letter():
    filt = MultiChoiceRegexFilter(regex_pattern=r"()()")

    resps = [[": B"]]
    docs = [{"choices": ["alpha", "beta"]}]

    assert filt.apply(resps, docs) == [["(B)"]]


def test_format_span_normalizes_label_only():
    # Labels are normalized, but entity text containing label-words as
    # substrings (e.g. "Company", "Country", "George") must be left intact.
    filt = SPANFilter()
    resps = [["ORGANIZATION: Shell Company $ LOCATION: Country Club $ PERSON: George"]]

    assert filt.apply(resps, [{}]) == [
        ["org: shell company $ loc: country club $ per: george"]
    ]


def test_multi_choice_regex_prefix_choice_does_not_shadow_longer_choice():
    # When one choice's text is a prefix of another, naming the longer choice in the
    # response must map to the longer choice's letter. Regression: the fallback regex
    # joined choices in list order, and leftmost-alternation let the shorter prefix
    # ("Guilty") shadow "Guilty of Romance", returning (A) instead of (B).
    filt = MultiChoiceRegexFilter(
        regex_pattern=r"()()",
        ignore_case=True,
        ignore_punctuation=True,
    )

    resps = [["the answer is Guilty of Romance"]]
    docs = [{"choices": ["Guilty", "Guilty of Romance"]}]

    assert filt.apply(resps, docs) == [["(B)"]]


def test_multi_choice_regex_prefix_fix_holds_under_task_config():
    # Every task that uses this filter passes group_select=-1 and a "(\\([A-Z]\\))"
    # pattern, not the defaults; the shorter choice named alone must still win.
    filt = MultiChoiceRegexFilter(
        regex_pattern=r"(\([A-Z]\))",
        group_select=-1,
        ignore_case=True,
        ignore_punctuation=True,
    )
    docs = [{"choices": ["Guilty", "Guilty of Romance"]}]

    assert filt.apply([["the answer is Guilty of Romance"]], docs) == [["(B)"]]
    assert filt.apply([["the answer is Guilty"]], docs) == [["(A)"]]


@pytest.mark.parametrize("variant", ["zeroshot", "cot_zeroshot"])
def test_bbh_multi_choice_regex_prefix_choice_does_not_shadow_longer_choice(variant):
    # bbh keeps its own copy of MultiChoiceRegexFilter, wired via
    # `!function utils.MultiChoiceRegexFilter`, so it needs the same longest-first
    # ordering. Mirrors the bbh_zeroshot_movie_recommendation filter config.
    path = Path(__file__).parent.parent / f"lm_eval/tasks/bbh/{variant}/utils.py"
    spec = importlib.util.spec_from_file_location(f"bbh_{variant}_utils", path)
    utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utils)

    filt = utils.MultiChoiceRegexFilter(
        regex_pattern=r"(\([A-Z]\))",
        group_select=0,
        ignore_case=True,
        ignore_punctuation=True,
    )
    docs = [
        {
            "input": "Find a movie similar to Batman Begins:\nOptions:\n"
            "(A) Batman\n(B) Batman Returns\n(C) Alien\n(D) Titanic"
        }
    ]

    assert filt.apply([["The answer is Batman Returns"]], docs) == [["(B)"]]
    assert filt.apply([["The answer is Batman"]], docs) == [["(A)"]]


@pytest.mark.parametrize(
    "filt, resps, before_error, error, expected",
    [
        (TakeFirstFilter(), [[], ["ok"]], [], IndexError, "ok"),
        (
            TakeKFilter(k=1),
            [["first"], None, ["ok"]],
            [["first"]],
            TypeError,
            ["ok"],
        ),
        (MajorityVoteFilter(), [[], ["ok"]], [], IndexError, ["ok"]),
    ],
)
def test_selection_defaults_resume_iteration_after_item_error(
    filt, resps, before_error, error, expected
):
    results = iter(filt.apply(resps, None))
    for value in before_error:
        assert next(results) == value
    with pytest.raises(error):
        next(results)
    assert next(results) == expected
    with pytest.raises(StopIteration):
        next(results)


@pytest.mark.parametrize(
    "resps, expected",
    [
        (["18", "18", "17"], "18"),
        (["first", "second", "second", "first"], "first"),
        (["[invalid]"] * 3 + ["18"] * 2, "[invalid]"),
        (["1,000"] * 2 + ["1000"] * 2 + ["900"] * 3, "900"),
        ([1, 2, 2], 2),
    ],
)
def test_majority_vote_defaults_preserve_raw_votes(resps, expected):
    assert list(MajorityVoteFilter().apply([resps], None)) == [[expected]]


@pytest.mark.parametrize(
    "resps, ignore, expected",
    [
        (["[invalid]"] * 36 + ["18"] * 28, ["[invalid]"], "18"),
        (["[invalid]", "18"], ["[invalid]"], "18"),
        (["[invalid]"] * 3, ["[invalid]"], "[invalid]"),
        (["missing"] * 3, ["missing"], "missing"),
        (["missing", "[invalid]"], ["[invalid]", "missing"], "missing"),
        (["[invalid]", "18", "17", "17"], ["[invalid]"], "17"),
    ],
)
def test_majority_vote_ignores_only_configured_values(resps, ignore, expected):
    filt = MajorityVoteFilter(ignore=ignore)
    assert list(filt.apply([resps], None)) == [[expected]]


@pytest.mark.parametrize(
    "resps, expected",
    [
        (["1,000"] * 20 + ["1000"] * 20 + ["900"] * 24, "1,000"),
        (["$1,000", "1000", "900"], "$1,000"),
        (["#### 1,000.", "1000", "900"], "#### 1,000."),
        (["[invalid]", "900", "1,000", "1000", "900"], "900"),
        (["[invalid]", "1,000", "900", "900", "1000"], "1,000"),
        (["1000", "1000.0", "1000.0"], "1000.0"),
        (["-1,000", "1000", "1000"], "1000"),
    ],
)
def test_majority_vote_normalizes_keys_and_preserves_first_spelling(resps, expected):
    filt = MajorityVoteFilter(
        ignore=["[invalid]"],
        regexes_to_ignore=[",", r"\$", r"(?s).*#### ", r"\.$"],
    )
    assert list(filt.apply([resps], None)) == [[expected]]


def test_majority_vote_ignores_raw_values_before_normalizing():
    filt = MajorityVoteFilter(ignore=["$invalid"], regexes_to_ignore=[r"\$"])
    assert list(filt.apply([["$invalid"] * 3 + ["invalid"]], None)) == [["invalid"]]


def test_majority_vote_normalization_is_independent_and_per_document():
    filt = MajorityVoteFilter(regexes_to_ignore=[","])
    resps = [["[invalid]"] * 3 + ["1,000", "1000"], ["1000", "1,000", "900"]]
    assert list(filt.apply(resps, None)) == [["[invalid]"], ["1000"]]


@pytest.mark.parametrize(
    "options", [{}, {"ignore": ["[invalid]"]}, {"regexes_to_ignore": [","]}]
)
def test_majority_vote_empty_input_keeps_existing_behavior(options):
    filt = MajorityVoteFilter(**options)
    assert list(filt.apply([], None)) == []
    with pytest.raises(IndexError):
        list(filt.apply([[]], None))


@pytest.fixture(scope="module", params=["gsm8k", "gsm8k_platinum"])
def self_consistency_tasks(request):
    directory = Path(__file__).parent.parent / "lm_eval/tasks" / request.param
    manager = TaskManager(include_path=str(directory), include_defaults=False)
    name = f"{request.param}_cot_self_consistency"

    def download(task, dataset_kwargs=None):
        task.dataset = {
            "test": Dataset.from_list(
                [{"question": "How many?", "answer": "#### 1000"}]
            )
        }

    # Exercise normal discovery, YAML inheritance and filter construction offline.
    with patch.object(ConfigurableTask, "download", download):
        tasks = manager.load([name, f"{name}_normalized"])["tasks"]
    return tasks[name], tasks[f"{name}_normalized"]


@pytest.mark.parametrize("task_family", ["gsm8k", "gsm8k_platinum"])
def test_normalized_self_consistency_tasks_are_not_in_existing_tags(task_family):
    directory = Path(__file__).parent.parent / "lm_eval/tasks" / task_family
    index = TaskIndex.build([directory])
    original = f"{task_family}_cot_self_consistency"
    normalized = f"{original}_normalized"

    for tag in ("chain_of_thought", "self_consistency"):
        assert original in index[tag].tags
        assert normalized not in index[tag].tags


@pytest.mark.parametrize(
    "first_eight, remaining, gold, expected_64, expected_8, score_64, score_8",
    [
        (["unparsed"] * 5 + ["18"] * 3, ["unparsed"] * 56, "18", "18", "18", 1, 1),
        (
            ["unparsed"] * 8,
            ["unparsed"] * 56,
            "1000",
            "[invalid]",
            "[invalid]",
            0,
            0,
        ),
        (
            ["1,000"] * 2 + ["1000"] * 2 + ["900"] * 4,
            ["1,000"] * 18 + ["1000"] * 18 + ["900"] * 20,
            "1000",
            "1,000",
            "1,000",
            1,
            1,
        ),
        (
            ["900"] * 4 + ["1,000"] * 2 + ["1000"] * 2,
            ["900"] * 28 + ["1000"] * 28,
            "1000",
            "900",
            "900",
            0,
            0,
        ),
        (["unparsed"] * 8, ["1000"] * 56, "1000", "1000", "[invalid]", 1, 0),
    ],
)
def test_normalized_self_consistency_pipelines(
    self_consistency_tasks,
    first_eight,
    remaining,
    gold,
    expected_64,
    expected_8,
    score_64,
    score_8,
):
    original, normalized = self_consistency_tasks
    resps = [
        "No matching answer" if value == "unparsed" else f"The answer is {value}."
        for value in first_eight + remaining
    ]
    instances = [
        Instance(
            request_type="generate_until",
            doc={"answer": f"#### {gold}"},
            arguments=(),
            idx=0,
            resps=resps.copy(),
        )
        for _ in (original, normalized)
    ]
    for task, instance in zip((original, normalized), instances, strict=True):
        for pipeline in task._filters:
            pipeline.apply([instance])
    original_instance, instance = instances
    assert instance.filtered_resps == {
        "score-first": original_instance.filtered_resps["score-first"],
        "maj@64": expected_64,
        "maj@8": expected_8,
    }
    for pipeline, expected_score in (("maj@64", score_64), ("maj@8", score_8)):
        assert normalized.process_results(
            instance.doc, [instance.filtered_resps[pipeline]]
        ) == {"exact_match": expected_score}
    assert normalized.config.repeats == original.config.repeats == 64
    assert normalized.config.generation_kwargs == original.config.generation_kwargs
    assert normalized.config.tag is None
    assert original.config.metadata["version"] == 2.0
    for pipeline in normalized.config.filter_list:
        for component in pipeline["filter"]:
            if component["function"] == "majority_vote":
                assert (
                    component["regexes_to_ignore"]
                    == normalized.config.metric_list[0]["regexes_to_ignore"]
                )
