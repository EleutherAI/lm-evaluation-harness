from copy import deepcopy
from types import SimpleNamespace

import pytest

from lm_eval.api.model import CacheHook, hash_args
from lm_eval.models.sglang_causallms import SGLangLM


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_sglang_request_stops_and_cache(thinking, batch_size, reverse):
    lm = object.__new__(SGLangLM)
    lm.batch_size = batch_size
    lm._max_length = 64
    lm._max_gen_toks = 32
    lm.add_bos_token = False
    lm.think_end_token = "</think>" if thinking else None
    lm.tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda _: "<eos>")
    lm.tok_encode = lambda texts, **kw: [[1] * len(t) for t in texts]
    cache = {}
    lm.cache_hook = CacheHook(SimpleNamespace(dbdict=cache))

    def generate(*, sampling_params, **kwargs):
        rows = []
        for params in sampling_params:
            text = ("work!?more</think>" if thinking else "") + "A!B?C<eos>"
            for stop in params["stop"]:
                text = text.split(stop, 1)[0]
            rows.append({"text": text})
        return rows

    lm.model = SimpleNamespace(generate=generate)
    pairs = [(("a", {"until": "!"}), "A"), (("long", {"until": ["?"]}), "A!B")]
    if reverse:
        pairs.reverse()
    expected = {hash_args("generate_until", args): answer for args, answer in pairs}
    requests = [SimpleNamespace(args=deepcopy(args)) for args, _ in pairs]
    assert lm.generate_until(requests, disable_tqdm=True) == [a for _, a in pairs]
    assert cache == expected
    assert [r.args for r in requests] == [args for args, _ in pairs]
