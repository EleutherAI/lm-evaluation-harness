from types import SimpleNamespace

import pytest

from lm_eval.models.sglang_causallms import SGLangLM
from lm_eval.models.trtllm_causallms import TRTLLM


@pytest.mark.parametrize(("backend", "window"), [(SGLangLM, 4), (TRTLLM, 3)])
@pytest.mark.parametrize("batch_size", [2, "auto"])
def test_rolling_scores_stream_across_documents(backend, window, batch_size):
    texts = ["123456789", "", "4", "56", "789"]
    requests = [SimpleNamespace(args=(text,)) for text in texts]
    encoded = []
    batches = []
    cached = []

    def encode(text):
        encoded.append(text)
        return list(map(int, text))

    def score(requests, disable_tqdm):
        if not batches and batch_size == 2:
            assert encoded == texts[:1]
        batches.append(requests)
        return [(-sum(tokens), False) for _, _, tokens in requests]

    model = SimpleNamespace(
        rank=0,
        batch_size=batch_size,
        max_length=5,
        prefix_token_id=0,
        tok_encode=encode,
        _loglikelihood_tokens=score,
        cache_hook=SimpleNamespace(add_partial=lambda *args: cached.append(args)),
    )
    totals = backend.loglikelihood_rolling(model, requests, disable_tqdm=True)
    assert totals == [-45, 0, -4, -11, -24]
    assert cached == [
        ("loglikelihood_rolling", (text,), total)
        for text, total in zip(texts, totals, strict=True)
    ]
    assert [len(batch) for batch in batches] == (
        [2, 2, 2] if batch_size == 2 else [5, 1]
    )
    assert batches[0][0] == (None, [0], list(range(1, window + 1)))
    assert encoded == texts
