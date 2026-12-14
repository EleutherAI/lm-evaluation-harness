from unittest.mock import MagicMock

from lm_eval.models.huggingface import HFLM


def test_tok_encode_strips_none_special_tokens_kwargs():
    lm = HFLM.__new__(HFLM)
    lm.tokenizer = MagicMock()
    lm.tokenizer.encode.return_value = [1, 2, 3]
    lm.add_bos_token = None
    lm.custom_prefix_token_id = None
    lm._prefix_token_id = 0
    lm.tokenizer.decode.return_value = "<bos>"

    tokens = lm.tok_encode("hello world", add_special_tokens=None)

    assert tokens == [1, 2, 3]
    lm.tokenizer.encode.assert_called_once_with("hello world")
