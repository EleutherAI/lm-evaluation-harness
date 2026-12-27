import pytest


def test_logits_cache_with_different_continuation_lengths(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from lm_eval.models.huggingface import HFLM

    # Exercise the real collator and scoring code without downloading a model.
    lm = HFLM.__new__(HFLM)
    lm.backend = "causal"
    lm._device = torch.device("cpu")
    lm._max_length = 8
    lm.batch_size_per_gpu = 2
    lm.softmax_dtype = None

    def model_call(inputs, **kwargs):
        # Each position predicts the next integer token.
        return torch.nn.functional.one_hot(inputs + 1, num_classes=3).float()

    monkeypatch.setattr(lm, "_model_call", model_call)
    # Both requests have the same model input [0, 1].
    requests = [(None, [0, 1], [2]), (None, [0], [1, 2])]

    lm.logits_cache = False
    uncached = lm._loglikelihood_tokens(requests, disable_tqdm=True)
    lm.logits_cache = True
    cached = lm._loglikelihood_tokens(requests, disable_tqdm=True)

    assert cached == uncached
