import copy
from types import SimpleNamespace

import pytest

from lm_eval.loggers.trackio_logger import _sample_to_trace


TRACKIO = SimpleNamespace(Trace=lambda **kwargs: kwargs)


@pytest.mark.parametrize(
    "output_type",
    ["generate_until", "loglikelihood", "multiple_choice", "loglikelihood_rolling"],
)
def test_saved_samples_keep_the_prompt(output_type):
    sample = {
        "arguments": {"gen_args_0": {"arg_0": "Question", "arg_1": " answer"}},
        "filtered_resps": ["answer"]
        if output_type == "generate_until"
        else [["-1.0", "False"]],
        "target": "gold",
        "doc_id": 3,
        "filter": "none",
        "metrics": ["acc"],
        "acc": 1.0,
    }
    if output_type == "loglikelihood_rolling":
        sample["filtered_resps"] = ["-1.0"]
    original = copy.deepcopy(sample)
    trace = _sample_to_trace(TRACKIO, sample, "task", output_type)
    assert trace["messages"][0] == {"role": "user", "content": "Question"}
    assert trace["metadata"]["target"] == "gold"
    assert trace["metadata"]["acc"] == 1.0
    assert sample == original


@pytest.mark.parametrize("persisted", [False, True])
def test_likelihood_greedy_flag_does_not_flip_after_serialization(persisted):
    result = ["-1.0", "False"] if persisted else [-1.0, False]
    sample = {"arguments": [("Question", " answer")], "filtered_resps": [result]}
    trace = _sample_to_trace(TRACKIO, sample, "task", "loglikelihood")
    assert (
        trace["messages"][1]["content"] == "continuation log-prob: -1.0\n\ngreedy=False"
    )


@pytest.mark.parametrize("persisted", [False, True])
def test_multiple_choice_logprobs_are_compared_numerically(persisted):
    results = (
        [["-1.0", "True"], ["-2.0", "False"]]
        if persisted
        else [[-1.0, True], [-2.0, False]]
    )
    sample = {
        "arguments": [("Question", " A"), ("Question", " B")],
        "filtered_resps": results,
    }
    trace = _sample_to_trace(TRACKIO, sample, "task", "multiple_choice")
    assert trace["messages"][1]["content"] == "selected choice 0"


@pytest.mark.parametrize(
    "arguments",
    [
        [("Question", {})],
        {"arg_0": {"arg_0": "Question"}},
        {"gen_args_0": {"arg_0": "Question"}},
    ],
)
def test_generation_keeps_memory_legacy_and_saved_argument_shapes(arguments):
    sample = {"arguments": arguments, "filtered_resps": ["answer"]}
    trace = _sample_to_trace(TRACKIO, sample, "task", "generate_until")
    assert trace["messages"] == [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "answer"},
    ]
