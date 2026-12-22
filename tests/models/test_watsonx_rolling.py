import sys
import types

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.models.ibm_watsonx_ai import WatsonxLLM


class _FakeModel:
    def __init__(self, input_tokens):
        self.input_tokens = input_tokens
        self.prompts = []

    def generate_text(self, prompt, params, raw_response):
        self.prompts.append(prompt)
        return {"results": [{"input_tokens": self.input_tokens}]}


def _make_lm(input_tokens):
    lm = WatsonxLLM.__new__(WatsonxLLM)
    LM.__init__(lm)
    lm.generate_params = {}
    lm.model = _FakeModel(input_tokens)
    lm._check_model_logprobs_support = lambda: None
    return lm


def _fake_watsonx_metanames(monkeypatch):
    metanames = types.ModuleType("ibm_watsonx_ai.metanames")
    metanames.GenTextParamsMetaNames = types.SimpleNamespace(
        MAX_NEW_TOKENS="max_new_tokens"
    )
    pkg = types.ModuleType("ibm_watsonx_ai")
    pkg.metanames = metanames
    monkeypatch.setitem(sys.modules, "ibm_watsonx_ai", pkg)
    monkeypatch.setitem(sys.modules, "ibm_watsonx_ai.metanames", metanames)


def test_loglikelihood_rolling_scores_whole_text(monkeypatch):
    _fake_watsonx_metanames(monkeypatch)
    # watsonx returns no logprob/rank for the first token.
    tokens = [
        {"text": "a"},
        {"text": "b", "logprob": -1.0, "rank": 1},
        {"text": "c", "logprob": -2.5, "rank": 2},
    ]
    lm = _make_lm(tokens)
    # loglikelihood_rolling requests carry a single-element args tuple.
    request = Instance("loglikelihood_rolling", {}, ("abc",), 0)

    assert lm.loglikelihood_rolling([request]) == [-3.5]
    assert lm.model.prompts == ["abc"]
