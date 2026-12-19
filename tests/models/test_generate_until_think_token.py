"""Regression tests for the integer ``think_end_token`` path in
``HFLM.generate_until``.

Controlled fixtures only: the HFLM under test is built without ``__init__``
and backed by in-memory id maps and a canned continuation, so no model or
dataset is downloaded. With an integer think token absent from the
continuation, the leading newline and indentation of a code answer must
survive - the same defect the string-token path had in #4458.
"""

from __future__ import annotations

import types

import torch

from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM


THINK_ID = 50000
EOS_ID = 2  # decodes to "\x01"; never appears in the fixtures' text
_ANSWER = "\n\n    return max(l)"


class _CharMap:
    """One sequential id per character; THINK_ID and EOS_ID decode to nothing."""

    def encode(self, text: str) -> list[int]:
        return [ord(ch) + 1 for ch in text]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(t - 1) for t in ids if t not in (THINK_ID, EOS_ID))


class _CacheHook:
    def add_partial(self, *args) -> None:
        pass


class _StubHFLM(HFLM):
    """The HFLM surface generate_until touches, without model or tokenizer init."""

    def __init__(self, continuation_ids: list[int], think_end_token):
        self._continuation_ids = continuation_ids
        self.think_end_token = think_end_token
        self._charmap = _CharMap()
        self._max_length = 1024
        self.batch_size_per_gpu = 1
        self._device = torch.device("cpu")
        self._rank = 0
        self._world_size = 1
        self.truncation = False
        self.backend = "causal"
        self.cache_hook = _CacheHook()
        self.tokenizer = types.SimpleNamespace(eos_token_id=EOS_ID)

    def tok_encode(self, string: str, **kwargs) -> list[int]:
        return self._charmap.encode(string)

    def tok_batch_encode(
        self,
        strings: list[str],
        padding_side: str = "left",
        left_truncate_len: int | None = None,
        truncation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids = [self._charmap.encode(s) for s in strings]
        return torch.tensor(ids), torch.ones_like(torch.tensor(ids))

    def tok_decode(self, tokens, skip_special_tokens: bool = True) -> str:
        if isinstance(tokens, int):
            tokens = [tokens]
        return self._charmap.decode(tokens, skip_special_tokens)

    def _model_generate(
        self,
        context,
        max_length: int,
        stop: list[str],
        **generation_kwargs,
    ) -> torch.Tensor:
        return torch.tensor([context[0].tolist() + self._continuation_ids])


def _generate_until(lm: HFLM, context: str) -> str:
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=(context, {"do_sample": False}),
        idx=0,
    )
    return lm.generate_until([request], disable_tqdm=True)[0]


def test_int_think_token_absent_keeps_leading_whitespace():
    """An int think token that never occurs must not lstrip the answer:
    the leading newline and indentation belong to the code continuation.
    """
    lm = _StubHFLM(_CharMap().encode(_ANSWER), THINK_ID)
    assert _generate_until(lm, "def f(xs):") == _ANSWER


def test_int_think_token_present_strips_trace():
    """When the int token does occur, everything before it is a thinking
    trace: drop it and lstrip what remains.
    """
    charmap = _CharMap()
    continuation = charmap.encode("let me think") + [THINK_ID] + charmap.encode(_ANSWER)
    lm = _StubHFLM(continuation, THINK_ID)
    assert _generate_until(lm, "def f(xs):") == "return max(l)"
