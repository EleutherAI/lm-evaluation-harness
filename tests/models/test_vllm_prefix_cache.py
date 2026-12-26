"""Tests that loglikelihood requests can reuse vLLM's prefix cache. CPU only.

`FakeLLM` follows vLLM's rules for `prompt_logprob_start` and the prefix cache, and
counts the prompt tokens it has to compute.
"""

import sys
from types import SimpleNamespace

import pytest


pytest.importorskip("vllm")

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.models import vllm_causallms
from lm_eval.models.vllm_causallms import VLLM


BLOCK = 4
FEWSHOT = list(range(100, 140))


def logprob(prefix, token):
    """A made-up model: the score depends on every token before it."""
    return -((sum(prefix) * 31 + len(prefix) * 7 + token) % 97 + 1) / 10


class FakeLLM:
    def __init__(
        self,
        vllm_version="0.34.0",
        enable_prefix_caching=True,
        cache_blocks=1000,
        **kwargs,
    ):
        self.accepts_start = vllm_version >= "0.34.0"
        self.enable_prefix_caching = enable_prefix_caching
        self.cache_blocks = cache_blocks
        self.cache = {}  # least recently used first
        self.computed = 0

    def generate(self, prompts, sampling_params, lora_request=None, use_tqdm=False):
        return [
            self._score(prompt["prompt_token_ids"], params)
            for prompt, params in zip(prompts, sampling_params, strict=True)
        ]

    def _score(self, tokens, params):
        start = getattr(params, "prompt_logprob_start", None)
        if start is not None:
            if not self.accepts_start:
                raise ValueError(
                    "prompt_logprob_start requires prompt_logprob_token_ids."
                )
            if start < 0:
                raise ValueError("prompt_logprob_start must be non-negative.")
            if start and start >= len(tokens) - 1:
                raise ValueError(
                    "prompt_logprob_start must be less than prompt_len - 1"
                )
        start = start or 0
        limit = 0 if getattr(params, "skip_reading_prefix_cache", True) else start
        blocks = [tuple(tokens[:i]) for i in range(BLOCK, len(tokens) + 1, BLOCK)]
        hit = 0
        for block in blocks:
            if len(block) > limit or block not in self.cache:
                break
            hit = len(block)
        if self.enable_prefix_caching:
            for block in reversed(blocks):  # the end of a prompt is dropped first
                self.cache.pop(block, None)
                self.cache[block] = True
            for block in list(self.cache)[: -self.cache_blocks]:
                del self.cache[block]
        self.computed += len(tokens) - hit

        prompt_logprobs = [None] * (start + 1)
        for i in range(start + 1, len(tokens)):
            top = (sum(tokens[:i]) + i) % 5  # sometimes the token itself
            prompt_logprobs.append(
                {
                    top: SimpleNamespace(logprob=-0.05),
                    tokens[i]: SimpleNamespace(logprob=logprob(tokens[:i], tokens[i])),
                }
            )
        return SimpleNamespace(prompt_logprobs=prompt_logprobs[: len(tokens)])


@pytest.fixture
def make_lm(monkeypatch):
    def _make(vllm_version="0.34.0", max_length=2048, batch_size="auto", **llm_kwargs):
        monkeypatch.setattr(vllm_causallms, "version", lambda name: vllm_version)
        monkeypatch.setattr(vllm_causallms, "SamplingParams", SimpleNamespace)
        monkeypatch.setattr(vllm_causallms, "TokensPrompt", dict)
        lm = VLLM.__new__(VLLM)
        LM.__init__(lm)
        lm.model = FakeLLM(vllm_version, **llm_kwargs)
        lm._max_length = max_length
        lm.batch_size = batch_size
        lm.data_parallel_size = 1
        lm.lora_request = None
        lm.enable_thinking = False
        return lm

    return _make


def expected(context, continuation, max_length=2048):
    """Score one request directly, without an engine."""
    tokens = (context + continuation)[-(max_length - 1) :]
    n = len(continuation)
    score = sum(
        logprob(tokens[:i], tokens[i]) for i in range(len(tokens) - n, len(tokens))
    )
    greedy = all(
        (sum(tokens[:i]) + i) % 5 == tokens[i]
        for i in range(len(tokens) - n, len(tokens))
    )
    return score, greedy


def multiple_choice(questions=3, answers=((1,), (2,), (3,), (4, 2))):
    """Questions that share their examples, each with several answer choices."""
    return [
        (None, [*FEWSHOT, 50 + q, 60 + q], list(answer))
        for q in range(questions)
        for answer in answers
    ]


def check_scores(lm, requests, max_length=2048):
    results = lm._loglikelihood_tokens(requests, disable_tqdm=True)
    for (_, context, continuation), (score, greedy) in zip(
        requests, results, strict=True
    ):
        want = expected(context, continuation, max_length)
        assert score == pytest.approx(want[0])
        assert greedy == want[1]
    return results


@pytest.mark.parametrize("batch_size", ["auto", 2])
def test_choices_reuse_the_shared_prompt(make_lm, batch_size):
    lm = make_lm(batch_size=batch_size)
    requests = multiple_choice()
    results = check_scores(lm, requests)
    assert {greedy for _, greedy in results} == {True, False}

    # The 40 example tokens are computed once, then only what follows them.
    prompt_tokens = sum(len(c) + len(a) for _, c, a in requests)
    assert lm.model.computed == prompt_tokens - (len(requests) - 1) * len(FEWSHOT)


def test_long_choices_reuse_the_question_in_a_small_cache(make_lm):
    """The choices of a question run one after another, whatever their length."""
    lm = make_lm(cache_blocks=8)
    questions = [[200 + 20 * q + i for i in range(17 + q)] for q in range(3)]
    answers = [[1], [2] * 5, [3] * 9]
    requests = [
        (None, question, answer) for answer in answers for question in questions
    ]
    check_scores(lm, requests)

    prompt_tokens = sum(len(c) + len(a) for _, c, a in requests)
    reused = 16 * len(questions) * (len(answers) - 1)
    assert lm.model.computed == prompt_tokens - reused


@pytest.mark.parametrize("vllm_version", ["0.18.0", "0.33.0", "0.34.0rc1"])
def test_older_vllm_scores_the_whole_prompt(make_lm, vllm_version):
    lm = make_lm(vllm_version)
    requests = multiple_choice()
    check_scores(lm, requests)
    assert lm.model.computed == sum(len(c) + len(a) for _, c, a in requests)


def test_prefix_caching_switched_off(make_lm):
    lm = make_lm(enable_prefix_caching=False)
    requests = multiple_choice()
    check_scores(lm, requests)
    assert lm.model.computed == sum(len(c) + len(a) for _, c, a in requests)


def test_empty_continuation(make_lm):
    lm = make_lm()
    requests = [(None, FEWSHOT, []), (None, FEWSHOT, [1])]
    results = check_scores(lm, requests)
    assert results[0] == (0, True)


def test_single_context_token(make_lm):
    """An empty context is scored after the prefix token alone."""
    check_scores(make_lm(), [(None, [0], [5, 6, 7]), (None, [0], [5])])


@pytest.mark.parametrize("context_left", [1, 6])
def test_context_cut_from_the_left(make_lm, context_left):
    max_length = context_left + 3
    requests = [(None, FEWSHOT, [3, 4]), (None, FEWSHOT, [4, 3])]
    check_scores(make_lm(max_length=max_length), requests, max_length)


def test_continuation_fills_the_whole_input(make_lm):
    """No context token is left, so there is no position to start from."""
    lm = make_lm(max_length=5)
    outputs = lm._model_generate([[1, 2, 3, 4]] * 2, generate=False, ctxlens=[0, -2])
    assert [len(output.prompt_logprobs) for output in outputs] == [4, 4]


def test_rolling(make_lm, monkeypatch):
    lm = make_lm(max_length=10)
    tokens = list(range(1, 21))
    monkeypatch.setattr(lm, "tok_encode", lambda *args, **kwargs: tokens)
    monkeypatch.setattr(VLLM, "prefix_token_id", 0)
    request = Instance(
        request_type="loglikelihood_rolling", doc={}, arguments=("text",), idx=0
    )
    # 8 new tokens per window, and the last window is filled up with context
    windows = [([0], tokens[:8]), ([8], tokens[8:16]), (tokens[11:16], tokens[16:])]
    assert lm.loglikelihood_rolling([request], disable_tqdm=True) == [
        pytest.approx(sum(expected(*window)[0] for window in windows))
    ]


def test_data_parallel(make_lm, monkeypatch):
    """Every replica gets the start positions of its own requests."""
    replicas = []

    def new_replica(**model_args):
        replicas.append(FakeLLM(**model_args))
        return replicas[-1]

    ray = SimpleNamespace(
        remote=lambda **kwargs: lambda fn: SimpleNamespace(remote=fn),
        get=lambda results: results,
        shutdown=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setattr(vllm_causallms, "LLM", new_replica)
    lm = make_lm()
    lm.data_parallel_size = 2
    lm.tensor_parallel_size = 1
    lm.model_args = {}
    requests = multiple_choice()
    check_scores(lm, requests)

    prompt_tokens = sum(len(c) + len(a) for _, c, a in requests)
    computed = sum(replica.computed for replica in replicas)
    assert len(replicas) == 2
    assert computed == prompt_tokens - (len(requests) - 2) * len(FEWSHOT)
