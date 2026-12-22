from types import SimpleNamespace

from lm_eval.api.instance import Instance
from lm_eval.api.model import CacheHook, CachingLM, hash_args
from lm_eval.models.nemo_lm import NeMoLM


def test_nemo_generate_until_writes_cache_under_generate_until(tmp_path):
    lm = NeMoLM.__new__(NeMoLM)
    lm._batch_size = 1
    lm._max_gen_toks = 8
    lm._max_length = 64
    lm.tokenizer = SimpleNamespace(ids_to_tokens=lambda ids: ["<eot>"], eos_id=0)
    lm.tok_encode = lambda s: [ord(c) for c in s]
    lm.tok_decode = lambda toks: "".join(chr(t) for t in toks)
    lm.model = None
    lm.generate = lambda *a, inputs, **k: {"sentences": [c + " answer" for c in inputs]}

    caching = CachingLM(lm, str(tmp_path / "cache.db"))
    lm.cache_hook = CacheHook(caching)

    args = ("ctx", {"until": ["\n"], "max_gen_toks": 8})
    inst = Instance(
        request_type="generate_until", doc={}, arguments=args, idx=0
    )
    lm.generate_until([inst])

    assert hash_args("generate_until", args) in caching.dbdict

