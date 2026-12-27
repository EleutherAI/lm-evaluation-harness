from __future__ import annotations

import math
from unittest.mock import Mock

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM


def _build_wordlevel_tokenizer(
    *,
    eod_id: int | None = None,
) -> PreTrainedTokenizerFast:
    unk_tok = "<unk>"
    vocab = {"<|endoftext|>": 0, unk_tok: 1, "<eos>": 2, "<bos>": 3}
    for idx in range(4, 32):
        vocab[f"t{idx}"] = idx
    raw_tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token=unk_tok))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        unk_token=unk_tok,
    )
    if eod_id is not None:
        tokenizer.eod_id = eod_id
    return tokenizer


def _build_offline_hflm(
    *,
    eod_id: int | None = None,
    config_bos_token_id: int | None = None,
    config_eos_token_id: int | list[int] | None = None,
    gen_bos_token_id: int | None = None,
    gen_eos_token_id: int | list[int] | None = None,
    prefix_token_id: int | None = None,
) -> HFLM:
    tokenizer = _build_wordlevel_tokenizer(eod_id=eod_id)
    config = GPT2Config(
        vocab_size=len(tokenizer.get_vocab()),
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=config_bos_token_id,
        eos_token_id=config_eos_token_id,
    )
    model = GPT2LMHeadModel(config).eval()
    model.generation_config.bos_token_id = gen_bos_token_id
    model.generation_config.eos_token_id = gen_eos_token_id
    return HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        device="cpu",
        dtype="float32",
        prefix_token_id=prefix_token_id,
    )


def test_qwen_style_eod_id_resolves_eot_and_empty_context_loglikelihood() -> None:
    lm = _build_offline_hflm(eod_id=0)

    assert lm.eot_token_id == 0
    assert lm.prefix_token_id == 0
    assert lm.tok_encode("t4 t5") == [4, 5]

    ll_res = lm.loglikelihood(
        [
            Instance(
                request_type="loglikelihood",
                doc={},
                arguments=("", "t4 t5"),
                idx=0,
            )
        ]
    )
    assert len(ll_res) == 1
    assert math.isfinite(ll_res[0][0])
    assert isinstance(ll_res[0][1], bool)

    rolling_res = lm.loglikelihood_rolling(
        [
            Instance(
                request_type="loglikelihood_rolling",
                doc={},
                arguments=("t4 t5",),
                idx=0,
            )
        ]
    )
    assert len(rolling_res) == 1
    assert math.isfinite(rolling_res[0])

    gen_res = lm.generate_until(
        [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=("t4", {"max_gen_toks": 3, "until": []}),
                idx=0,
            )
        ]
    )
    assert len(gen_res) == 1
    assert isinstance(gen_res[0], str)


def test_falls_back_to_config_and_generation_config_token_ids() -> None:
    # Case A: Qwen-7B style where config omits eos_token_id, generation_config sets it.
    lm_gen_cfg = _build_offline_hflm(gen_eos_token_id=2)
    assert lm_gen_cfg.eot_token_id == 2
    assert lm_gen_cfg.prefix_token_id == 2
    ll_res = lm_gen_cfg.loglikelihood(
        [
            Instance(
                request_type="loglikelihood",
                doc={},
                arguments=("", "t4 t5"),
                idx=0,
            )
        ]
    )
    assert len(ll_res) == 1
    assert math.isfinite(ll_res[0][0])

    # Case B: list-valued config.eos_token_id extracts the first integer ID.
    lm_list_eos = _build_offline_hflm(
        config_eos_token_id=[2, 4],
        gen_eos_token_id=[2, 4],
    )
    assert lm_list_eos.eot_token_id == 2
    assert lm_list_eos.prefix_token_id == 2

    # Case C: config defines both bos_token_id and eos_token_id while tokenizer omits them.
    lm_cfg_both = _build_offline_hflm(
        config_bos_token_id=3,
        config_eos_token_id=2,
        gen_bos_token_id=3,
        gen_eos_token_id=2,
    )
    assert lm_cfg_both.prefix_token_id == 3
    assert lm_cfg_both.eot_token_id == 2


def test_falls_back_to_pad_token_id_when_bos_and_eos_missing_everywhere() -> None:
    lm = _build_offline_hflm()

    assert lm.eot_token_id is None
    assert isinstance(lm.prefix_token_id, int)
    assert lm.prefix_token_id == lm.tokenizer.pad_token_id
    assert lm.tok_encode("t4 t5") == [4, 5]

    ll_res = lm.loglikelihood(
        [
            Instance(
                request_type="loglikelihood",
                doc={},
                arguments=("", "t4 t5"),
                idx=0,
            )
        ]
    )
    assert len(ll_res) == 1
    assert math.isfinite(ll_res[0][0])

    rolling_res = lm.loglikelihood_rolling(
        [
            Instance(
                request_type="loglikelihood_rolling",
                doc={},
                arguments=("t4 t5",),
                idx=0,
            )
        ]
    )
    assert len(rolling_res) == 1
    assert math.isfinite(rolling_res[0])

    gen_res = lm.generate_until(
        [
            Instance(
                request_type="generate_until",
                doc={},
                arguments=("t4", {"max_gen_toks": 3, "until": []}),
                idx=0,
            )
        ]
    )
    assert len(gen_res) == 1
    assert isinstance(gen_res[0], str)


def test_custom_prefix_token_id_takes_precedence() -> None:
    lm = _build_offline_hflm(eod_id=0, config_bos_token_id=3, prefix_token_id=5)

    assert lm.prefix_token_id == 5


def test_tok_encode_handles_none_or_empty_decoded_prefix_token() -> None:
    mock_none = Mock()
    mock_none.add_bos_token = None
    mock_none.prefix_token_id = None
    mock_none.tokenizer.encode.return_value = [4, 5]

    assert HFLM.tok_encode(mock_none, "t4 t5") == [4, 5]
    mock_none.tokenizer.decode.assert_not_called()
    mock_none.tokenizer.encode.assert_called_once_with("t4 t5")

    mock_empty = Mock()
    mock_empty.add_bos_token = None
    mock_empty.prefix_token_id = 0
    mock_empty.tokenizer.decode.return_value = ""
    mock_empty.tokenizer.encode.return_value = [4, 5]

    assert HFLM.tok_encode(mock_empty, "t4 t5") == [4, 5]
    mock_empty.tokenizer.decode.assert_called_once_with(0)
    mock_empty.tokenizer.encode.assert_called_once_with("t4 t5")
