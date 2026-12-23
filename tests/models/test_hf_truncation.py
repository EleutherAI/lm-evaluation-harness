"""Check that HFLM keeps the end of over-long prompts when `truncation=True`."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from lm_eval.models.huggingface import HFLM


WORDS = [f"w{i}" for i in range(10)]
PAD, BOS = "<pad>", "<bos>"
PAD_ID, BOS_ID = 10, 11


@pytest.fixture
def make_lm():
    """Build an HFLM around a local tokenizer, without loading model weights."""

    def _make_lm(add_bos=False, backend="causal"):
        vocab = {word: i for i, word in enumerate([*WORDS, PAD, BOS])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token=PAD))
        tokenizer.pre_tokenizer = WhitespaceSplit()
        if add_bos:
            tokenizer.post_processor = TemplateProcessing(
                single=f"{BOS} $A", special_tokens=[(BOS, BOS_ID)]
            )
        lm = HFLM.__new__(HFLM)
        lm.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            pad_token=PAD,
            bos_token=BOS,
            model_max_length=6,
        )
        lm.backend = backend
        lm.add_bos_token = None
        return lm

    return _make_lm


@pytest.mark.parametrize("backend", ["causal", "seq2seq"])
@pytest.mark.parametrize("add_bos", [False, True])
@pytest.mark.parametrize("truncation", [False, True])
def test_long_prompt_keeps_its_end(make_lm, truncation, add_bos, backend):
    lm = make_lm(add_bos, backend)

    input_ids, attention_mask = lm.tok_batch_encode(
        [" ".join(WORDS), "w0"], left_truncate_len=4, truncation=truncation
    )

    short = [PAD_ID, PAD_ID, BOS_ID if add_bos else PAD_ID, 0]
    assert input_ids.tolist() == [[6, 7, 8, 9], short]
    assert attention_mask.tolist() == [[1, 1, 1, 1], [int(i != PAD_ID) for i in short]]


def test_native_truncation_keeps_bos_and_end(make_lm):
    input_ids, _ = make_lm(add_bos=True).tok_batch_encode(
        [" ".join(WORDS)], truncation=True
    )

    assert input_ids.tolist() == [[BOS_ID, 5, 6, 7, 8, 9]]


def test_truncation_side_is_restored(make_lm):
    lm = make_lm()
    lm.tokenizer.truncation_side = "right"

    lm.tok_batch_encode([" ".join(WORDS)], truncation=True)

    assert lm.tokenizer.truncation_side == "right"
