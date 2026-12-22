from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lm_eval.api.instance import Instance
from lm_eval.models.nemo_lm import NeMoLM


def _make_lm(captured):
    lm = object.__new__(NeMoLM)
    lm._max_length = 128
    lm._max_gen_toks = 16
    lm._batch_size = 1
    lm.tokenizer = SimpleNamespace(
        text_to_ids=lambda s: list(range(len(s))),
        ids_to_text=lambda ids: "x" * len(ids),
        ids_to_tokens=lambda ids: ["<eos>"],
        eos_id=0,
    )
    lm.cache_hook = MagicMock()
    lm.model = object()

    def generate(model, inputs, **kwargs):
        captured.update(kwargs)
        return {"sentences": [s + " answer" for s in inputs]}

    lm.generate = generate
    return lm


@pytest.mark.parametrize("until", ["###", ["###"]])
def test_generate_until_accepts_str_or_list_until(until):
    captured = {}
    lm = _make_lm(captured)
    req = Instance(
        request_type="generate_until",
        doc={},
        arguments=("ctx", {"until": until}),
        idx=0,
    )
    assert lm.generate_until([req]) == [" answer"]
    assert captured["end_strings"] == ["###", "<eos>"]
