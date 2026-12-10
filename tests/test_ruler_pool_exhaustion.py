"""Finite RULER pools must not silently produce much shorter contexts."""

import importlib
import logging
from types import SimpleNamespace

import pytest

from lm_eval.tasks.ruler import qa_utils


class WordTokenizer:
    """Local tokenizer with a call limit to catch non-terminating samplers."""

    def __init__(self, tokens_per_word=1):
        self.calls = 0
        self.tokens_per_word = tokens_per_word

    def __call__(self, text):
        self.calls += 1
        if self.calls > 2000:
            raise KeyboardInterrupt("sampler did not terminate")
        return SimpleNamespace(input_ids=text.split() * self.tokens_per_word)


@pytest.fixture
def cwe(monkeypatch):
    pytest.importorskip("wonderwords")
    module = importlib.import_module("lm_eval.tasks.ruler.cwe_utils")
    # Enough for both the 20-word and 40-word demonstration prompts.
    monkeypatch.setattr(module, "WORDS", [f"word{i}" for i in range(50)])
    return module


@pytest.fixture
def niah(monkeypatch):
    wonderwords = pytest.importorskip("wonderwords")
    nltk = pytest.importorskip("nltk")
    # Avoid expanding the real adjective/noun product or downloading punkt.
    monkeypatch.setattr(
        wonderwords,
        "RandomWord",
        lambda: SimpleNamespace(
            _categories={"nouns": ["cat"], "adjectives": ["blue"], "verbs": ["run"]}
        ),
    )
    monkeypatch.setattr(nltk.data, "find", lambda *args: True)
    module = importlib.import_module("lm_eval.tasks.ruler.prepare_niah")
    monkeypatch.setattr(module, "WORDS", ["blue-cat"])
    monkeypatch.setattr(module, "cached_sent_tokenize", lambda text: [text])
    return module


def pool_warnings(caplog):
    return [r.message for r in caplog.records if "pool exhausted" in r.message]


def assert_warning(caplog, task, samples, requested):
    messages = pool_warnings(caplog)
    assert len(messages) == 1
    message = messages[0]
    assert task in message
    assert f"max_seq_length={requested}" in message
    low = min(s["length"] for s in samples)
    high = max(s["length"] for s in samples)
    assert f"actual length={low}-{high} tokens" in message
    assert f"pool exhausted for {len(samples)} sample(s)" in message
    assert "including reserved generation tokens" in message
    assert all(s["length"] < 0.9 * requested for s in samples)
    assert all(s["max_length"] == requested for s in samples)


@pytest.mark.parametrize("requested", [4096, 262144])
def test_cwe_exhausted_pool_warns_once(cwe, caplog, requested):
    caplog.set_level(logging.WARNING)
    samples = cwe.sys_word_pair_random(3, requested, tokenizer=WordTokenizer())
    assert len(samples) == 3
    assert_warning(caplog, "ruler_cwe", samples, requested)


@pytest.mark.parametrize(
    "builder_name,task",
    [("get_squad", "ruler_qa_squad"), ("get_hotpotqa", "ruler_qa_hotpot")],
)
def test_qa_builders_identify_exhausted_task(monkeypatch, caplog, builder_name, task):
    docs = [f"document{i} answer" for i in range(3)]
    qas = [
        {"query": "question?", "outputs": ["answer"], "context": [0]}
        for _ in range(500)
    ]
    monkeypatch.setattr(qa_utils, "read_squad", lambda: (qas, docs.copy()))
    monkeypatch.setattr(qa_utils, "read_hotpotqa", lambda: (qas, docs.copy()))
    monkeypatch.setattr(qa_utils, "get_tokenizer", lambda _: WordTokenizer())
    caplog.set_level(logging.WARNING)
    samples = list(
        getattr(qa_utils, builder_name)(tokenizer="stub", max_seq_lengths=[4096])[
            "test"
        ]
    )
    assert len(samples) == 500
    assert_warning(caplog, task, samples, 4096)


@pytest.mark.parametrize(
    "builder_name",
    [
        "niah_single_2",
        "niah_single_3",
        "niah_multikey_1",
        "niah_multivalue",
        "niah_multiquery",
    ],
)
def test_essay_builders_identify_exhausted_task(
    niah, monkeypatch, caplog, builder_name
):
    builders = importlib.import_module("lm_eval.tasks.ruler.niah_utils")
    monkeypatch.setattr(builders, "get_haystack", lambda **kwargs: ["essay"] * 20)
    monkeypatch.setattr(builders, "get_tokenizer", lambda _: WordTokenizer())
    caplog.set_level(logging.WARNING)
    samples = list(
        getattr(builders, builder_name)(tokenizer="stub", max_seq_lengths=[4096])[
            "test"
        ]
    )
    assert len(samples) == 500
    assert_warning(caplog, builder_name, samples, 4096)
    assert all(all(answer in s["input"] for answer in s["outputs"]) for s in samples)


@pytest.mark.parametrize("requested", [1800, 4096])
def test_cwe_unexhausted_pool_does_not_warn(cwe, monkeypatch, caplog, requested):
    monkeypatch.setattr(cwe, "WORDS", [f"word{i}" for i in range(1000)])
    samples = cwe.sys_word_pair_random(3, requested, tokenizer=WordTokenizer())
    assert len(samples) == 3
    assert all(s["length"] <= requested for s in samples)
    assert not pool_warnings(caplog)


def test_qa_unexhausted_pool_does_not_warn(caplog):
    docs = [" ".join([f"word{i}"] * 20) for i in range(300)]
    qas = [{"query": "question?", "outputs": ["answer"], "context": [0]}] * 3
    samples = qa_utils.generate_samples(WordTokenizer(), docs, qas, 4096, num_samples=3)
    assert len(samples) == 3
    assert all(0.9 * 4096 <= s["length"] <= 4096 for s in samples)
    assert not pool_warnings(caplog)


@pytest.mark.parametrize(
    "haystack_type,requested", [("essay", 4096), ("repeat", 4096), ("needle", 262144)]
)
def test_niah_sufficient_material_does_not_warn(niah, caplog, haystack_type, requested):
    haystack = (
        ["essay"] * 5000
        if haystack_type == "essay"
        else niah.get_haystack(haystack_type)
    )
    samples = niah.generate_samples(
        haystack,
        WordTokenizer(tokens_per_word=64 if requested > 131072 else 1),
        max_seq_length=requested,
        type_haystack=haystack_type,
        type_needle_k="words",
        type_needle_v="numbers",
        template="{context} {query}",
        num_samples=3,
    )
    assert len(samples) == 3
    assert all(s["length"] <= requested for s in samples)
    assert not pool_warnings(caplog)


def test_exhausted_qa_pool_near_target_does_not_warn(caplog):
    docs = ["word " * 3700]
    qas = [{"query": "question?", "outputs": ["answer"], "context": [0]}] * 3
    samples = qa_utils.generate_samples(WordTokenizer(), docs, qas, 4096, num_samples=3)
    assert len(samples) == 3
    assert all(0.9 * 4096 <= s["length"] <= 4096 for s in samples)
    assert not pool_warnings(caplog)


def test_qa_step_size_underfill_is_not_pool_exhaustion(caplog):
    docs = ["word " * 300 for _ in range(20)]
    qas = [{"query": "question?", "outputs": ["answer"], "context": [0]}] * 3
    samples = qa_utils.generate_samples(WordTokenizer(), docs, qas, 4096, num_samples=3)
    assert len(samples) == 3
    assert all(s["length"] < 0.9 * 4096 for s in samples)
    assert not pool_warnings(caplog)


def test_qa_warning_excludes_samples_shrunk_after_pool_was_reached(caplog):
    docs = ["word " * 100 for _ in range(3)]
    qas = [
        {"query": "question?", "outputs": ["answer"], "context": [0]},
        {"query": "question " * 300, "outputs": ["answer"], "context": [0]},
    ]
    samples = qa_utils.generate_samples(WordTokenizer(), docs, qas, 600, num_samples=2)
    assert len(samples) == 2
    assert all(s["length"] < 0.9 * 600 for s in samples)
    (message,) = pool_warnings(caplog)
    assert "pool exhausted for 1 sample(s)" in message
    length = samples[0]["length"]
    assert f"actual length={length}-{length} tokens" in message


def test_cwe_warns_separately_for_each_requested_length(cwe, caplog):
    for requested in (4096, 8192):
        cwe.sys_word_pair_random(3, requested, tokenizer=WordTokenizer())
    messages = pool_warnings(caplog)
    assert len(messages) == 2
    assert "max_seq_length=4096" in messages[0]
    assert "max_seq_length=8192" in messages[1]


@pytest.mark.parametrize("actual_length", [899, 900, 901])
def test_exhaustion_warning_threshold(actual_length, caplog):
    qas = [{"query": "question?", "outputs": ["answer"], "context": [0]}]
    tokenizer = WordTokenizer()
    empty_input, _ = qa_utils.generate_input_output(0, 1, qas, [""])
    overhead = len(tokenizer(empty_input).input_ids) + 32
    docs = ["word " * (actual_length - overhead)]
    samples = qa_utils.generate_samples(tokenizer, docs, qas, 1000, num_samples=1)
    assert samples[0]["length"] == actual_length
    assert len(pool_warnings(caplog)) == (actual_length < 900)


def test_qa_warning_reports_only_underfilled_samples(caplog):
    docs = ["document answer"] * 3
    qas = [
        {"query": "question " * words, "outputs": ["answer"], "context": [0]}
        for words in (1, 800, 850)
    ]
    samples = qa_utils.generate_samples(WordTokenizer(), docs, qas, 1000, num_samples=3)
    assert len(samples) == 3
    assert samples[0]["length"] < samples[1]["length"] < 900 <= samples[2]["length"]
    # All samples use the whole pool; only the first two are below the threshold.
    assert_warning(caplog, "ruler_qa", samples[:2], 1000)


def test_cwe_warning_excludes_sample_shrunk_after_pool_was_reached(
    cwe, monkeypatch, caplog
):
    generate = cwe.generate_input_output
    full_pool_calls = 0

    def variable_length_input(num_words, max_seq_length):
        nonlocal full_pool_calls
        example, text, answer = generate(num_words, max_seq_length)
        if num_words == len(cwe.WORDS):
            full_pool_calls += 1
            if full_pool_calls == 2:
                # The first full-pool call sizes the context. Make the first
                # actual sample overflow, as variable tokenization can do.
                text = "overflow " * max_seq_length + text
        return example, text, answer

    monkeypatch.setattr(cwe, "generate_input_output", variable_length_input)
    samples = cwe.sys_word_pair_random(3, 4096, tokenizer=WordTokenizer())
    assert len(samples) == 3
    assert samples[0]["length"] < samples[1]["length"] < 0.9 * 4096
    assert_warning(caplog, "ruler_cwe", samples[1:], 4096)


def test_essay_warning_excludes_sample_shrunk_after_pool_was_reached(
    niah, monkeypatch, caplog
):
    haystack = ["essay"] * 1000
    generate = niah.generate_input_output
    full_pool_calls = 0

    def variable_length_input(num_haystack, *args, **kwargs):
        nonlocal full_pool_calls
        text, answer, query = generate(num_haystack, *args, **kwargs)
        if num_haystack == len(haystack):
            full_pool_calls += 1
            if full_pool_calls == 2:
                text = "overflow " * 4096 + text
        return text, answer, query

    monkeypatch.setattr(niah, "generate_input_output", variable_length_input)
    samples = niah.generate_samples(
        haystack,
        WordTokenizer(),
        max_seq_length=4096,
        type_haystack="essay",
        type_needle_k="words",
        type_needle_v="numbers",
        template="{context} {query}",
        num_samples=3,
    )
    assert len(samples) == 3
    assert samples[0]["length"] < samples[1]["length"] < 0.9 * 4096
    assert_warning(caplog, "niah", samples[1:], 4096)
