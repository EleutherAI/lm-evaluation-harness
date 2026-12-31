from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lm_eval.models.sglang_causallms import SGLangLM


@pytest.fixture
def lm():
    model = object.__new__(SGLangLM)
    model._max_length = 4
    model._max_gen_toks = 4
    model.batch_size = 2
    model.add_bos_token = False
    model.think_end_token = None
    model.tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda _: "<eos>")
    model.tok_encode = lambda contexts, **kw: [[1, 2, 3] for _ in contexts]
    model.cache_hook = Mock()
    model._model_generate = Mock(return_value=[{"text": "ok"}])
    return model


@pytest.mark.parametrize("kwargs", [{}, {"max_gen_toks": 4}, {"max_gen_toks": 5}])
def test_no_prompt_room_rejected_before_generation(lm, kwargs):
    request = SimpleNamespace(args=("prompt", kwargs))
    with pytest.raises(ValueError, match=r"max_gen_toks=.*max_length=4"):
        lm.generate_until([request], disable_tqdm=True)
    lm._model_generate.assert_not_called()
    lm.cache_hook.add_partial.assert_not_called()


@pytest.mark.parametrize(("budget", "expected"), [(3, [3]), (1, [1, 2, 3])])
def test_generation_reserves_the_requested_budget(lm, budget, expected):
    request = SimpleNamespace(args=("prompt", {"max_gen_toks": budget}))
    assert lm.generate_until([request], disable_tqdm=True) == ["ok"]
    payload = lm._model_generate.call_args.kwargs
    assert payload["requests"] == [expected]
    assert payload["sampling_params"][0]["max_new_tokens"] == budget
