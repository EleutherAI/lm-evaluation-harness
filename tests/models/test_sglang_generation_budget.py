"""Check the SGLang engine arguments without loading a model or requiring CUDA."""

from unittest.mock import Mock

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.sglang_causallms import SGLangLM


@pytest.fixture
def lm():
    lm = SGLangLM.__new__(SGLangLM)
    lm._max_length = 8
    lm._max_gen_toks = 5
    lm.batch_size = 1
    lm.add_bos_token = False
    lm.think_end_token = None
    lm.cache_hook = Mock()
    lm.tokenizer = Mock(eos_token_id=0)
    lm.tokenizer.decode.return_value = "</s>"
    lm.tokenizer.return_value.input_ids = [list(range(8))]
    lm.model = Mock()
    lm.model.generate.return_value = [{"text": "answer"}]
    return lm


@pytest.mark.parametrize(
    "options, budget",
    [
        ({"max_new_tokens": 2}, 2),
        ({"max_tokens": 3}, 3),
        ({"max_completion_tokens": 4}, 4),
        ({"max_completion_tokens": 7}, 7),
        ({"max_gen_toks": 2, "max_new_tokens": 3, "max_tokens": 4}, 2),
        ({"until": None, "do_sample": False, "temperature": 0.7}, 5),
        ({}, 5),
    ],
)
def test_generation_budget_controls_prompt_and_sampling(lm, options, budget):
    request = Instance("generate_until", {}, ("prompt", options.copy()), 0)

    lm.generate_until([request], disable_tqdm=True)

    sent = lm.model.generate.call_args.kwargs
    assert sent["input_ids"] == [list(range(budget, 8))]
    params = sent["sampling_params"][0]
    assert params["max_new_tokens"] == budget
    assert not {"max_gen_toks", "max_tokens", "max_completion_tokens"} & params.keys()
    assert params["stop"] == ["</s>"]
    assert params["temperature"] == 0.0
    assert "do_sample" not in params
    assert request.args[1] == options


@pytest.mark.parametrize(
    "key", ["max_gen_toks", "max_new_tokens", "max_tokens", "max_completion_tokens"]
)
@pytest.mark.parametrize("budget", [8, 9])
def test_generation_budget_must_leave_room_for_prompt(lm, key, budget):
    request = Instance("generate_until", {}, ("prompt", {key: budget}), 0)

    with pytest.raises(ValueError, match="at least one prompt token"):
        lm.generate_until([request], disable_tqdm=True)

    lm.model.generate.assert_not_called()


def test_custom_stops_and_sampling_are_preserved(lm):
    options = {"until": ["END"], "do_sample": True, "temperature": 0.7}
    request = Instance("generate_until", {}, ("prompt", options), 0)

    lm.generate_until([request], disable_tqdm=True)

    params = lm.model.generate.call_args.kwargs["sampling_params"][0]
    assert params["stop"] == ["END", "</s>"]
    assert params["temperature"] == 0.7
    assert "do_sample" not in params
    assert options == {"until": ["END"], "do_sample": True, "temperature": 0.7}


def test_invalid_stop_type_is_rejected(lm):
    request = Instance("generate_until", {}, ("prompt", {"until": 123}), 0)

    with pytest.raises(ValueError, match="until"):
        lm.generate_until([request], disable_tqdm=True)

    lm.model.generate.assert_not_called()
