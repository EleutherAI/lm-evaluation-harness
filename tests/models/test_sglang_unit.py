from types import SimpleNamespace
from unittest.mock import MagicMock

from lm_eval.api.instance import Instance
from lm_eval.models.sglang_causallms import SGLangLM


class _FakeTokenizer:
    def __init__(self, bos_str="<bos>", bos_id=1, eos_str="<eos>", eos_id=2):
        self.bos_token = bos_str
        self.bos_token_id = bos_id
        self.eos_token = eos_str
        self.eos_token_id = eos_id
        self.calls: list[tuple[list[str], dict]] = []

    def decode(self, token_id):
        if token_id == self.bos_token_id:
            return self.bos_token
        if token_id == self.eos_token_id:
            return self.eos_token
        return ""

    def __call__(self, texts, **kwargs):
        items = [texts] if isinstance(texts, str) else list(texts)
        self.calls.append((items, kwargs))
        add_special = kwargs.get("add_special_tokens", False)
        encoded = []
        for idx, text in enumerate(items):
            prefix = [self.bos_token_id] if add_special else []
            # Distinct token IDs per length/index for ordering assertions.
            encoded.append(prefix + [100 + idx, 200 + len(text), 300])
        out = encoded[0] if isinstance(texts, str) else encoded
        return SimpleNamespace(input_ids=out)


def _make_model(add_bos_token=False, bos_str="<bos>", bos_id=1):
    lm = SGLangLM.__new__(SGLangLM)
    lm.tokenizer = _FakeTokenizer(bos_str=bos_str, bos_id=bos_id)
    lm.batch_size = 2
    lm._max_length = 128
    lm._max_gen_toks = 16
    lm._rank = 0
    lm.add_bos_token = add_bos_token
    lm.custom_prefix_token_id = None
    lm.think_end_token = None
    lm.cache_hook = MagicMock()
    lm.model = None
    return lm


def _make_instance(context: str, gen_kwargs: dict, idx: int) -> Instance:
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(context, gen_kwargs),
        idx=idx,
    )


def test_generate_until_uses_per_request_until_and_gen_kwargs():
    lm = _make_model(add_bos_token=False)
    gen_kwargs_1 = {"until": ["END1"], "temperature": 0.1}
    gen_kwargs_2 = {"until": ["END2"], "temperature": 0.9}
    requests = [
        _make_instance("first prompt", gen_kwargs_1, 0),
        _make_instance("second prompt", gen_kwargs_2, 1),
    ]

    # SGLangLM sorts contexts by descending encoded length; give both prompts
    # identical length so their order in the batch is deterministic.
    lm.tokenizer = _FakeTokenizer()
    assert len("first prompt!") == len("second prompt")
    requests[0] = _make_instance("first prompt!", gen_kwargs_1, 0)

    def fake_model_generate(requests, generate=False, sampling_params=None):
        assert len(requests) == 2
        return [
            {"text": "answer1 END1 trailing"},
            {"text": "answer2 END2 trailing"},
        ]

    lm._model_generate = fake_model_generate

    outputs = lm.generate_until(requests, disable_tqdm=True)

    assert outputs == ["answer1 ", "answer2 "]
    cache_calls = [call.args for call in lm.cache_hook.add_partial.call_args_list]
    assert cache_calls == [
        ("generate_until", ("first prompt!", gen_kwargs_1), "answer1 "),
        ("generate_until", ("second prompt", gen_kwargs_2), "answer2 "),
    ]


def test_tok_encode_respects_explicit_add_special_tokens_false():
    lm = _make_model(add_bos_token=True)

    tokens = lm.tok_encode("hello", add_special_tokens=False)

    assert lm.tokenizer.calls == [
        (
            ["hello"],
            {
                "add_special_tokens": False,
                "truncation": False,
                "return_attention_mask": False,
            },
        )
    ]
    assert tokens[0] != lm.tokenizer.bos_token_id


def test_tok_encode_skips_bos_when_prefix_already_present():
    lm = _make_model(add_bos_token=True)

    encoded = lm.tok_encode(["<bos>already", "plain"], add_special_tokens=None)

    assert len(encoded) == 2
    assert encoded[0][0] != lm.tokenizer.bos_token_id
    assert encoded[1][0] == lm.tokenizer.bos_token_id
    assert lm.tokenizer.calls == [
        (
            ["<bos>already"],
            {
                "add_special_tokens": False,
                "truncation": False,
                "return_attention_mask": False,
            },
        ),
        (
            ["plain"],
            {
                "add_special_tokens": True,
                "truncation": False,
                "return_attention_mask": False,
            },
        ),
    ]


def test_tok_encode_handles_empty_input():
    lm = _make_model(add_bos_token=True)

    assert lm.tok_encode("") == []
    assert lm.tok_encode([]) == []
    assert lm.tokenizer.calls == []


def test_tok_encode_left_truncates_single_and_batch():
    lm = _make_model(add_bos_token=False)

    single = lm.tok_encode("hello", left_truncate_len=2)
    batch = lm.tok_encode(["hello", "world!"], left_truncate_len=2)

    assert len(single) == 2
    assert [len(item) for item in batch] == [2, 2]
