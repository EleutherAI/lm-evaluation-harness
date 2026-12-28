"""Offline regressions for prompt truncation in the decoder-only Neuron adapter."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from lm_eval.models.neuron_optimum import NEURON_HF


PROMPT = "example one example two example three actual question answer"
PAD, UNK, BOS = "<pad>", "<unk>", "<bos>"
VOCAB = {
    PAD: 0,
    UNK: 1,
    BOS: 2,
    "example": 3,
    "one": 4,
    "two": 5,
    "three": 6,
    "actual": 7,
    "question": 8,
    "answer": 9,
}


def make_adapter(add_bos=False):
    """Use a real tokenizer without loading any Neuron model or weights."""
    tokenizer = Tokenizer(WordLevel(VOCAB, unk_token=UNK))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.post_processor = TemplateProcessing(
        single=f"{BOS} $A", special_tokens=[(BOS, VOCAB[BOS])]
    )
    adapter = object.__new__(NEURON_HF)
    adapter.add_bos_token = add_bos
    adapter.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token=PAD,
        unk_token=UNK,
        bos_token=BOS,
        model_max_length=6,
        padding_side="right",
        truncation_side="right",
    )
    return adapter


@pytest.mark.parametrize("truncation", [False, True])
@pytest.mark.parametrize("add_bos", [False, True])
def test_batch_encoding_preserves_final_question(truncation, add_bos):
    adapter = make_adapter(add_bos)
    tokens, mask = adapter.tok_batch_encode(
        [PROMPT, "answer"], left_truncate_len=3, truncation=truncation
    )
    # The actual question/answer prefix must remain after truncation. The
    # shorter prompt is left-padded, with padding excluded from attention.
    short_ids = [0, 2 if add_bos else 0, 9]
    assert tokens.tolist() == [[7, 8, 9], short_ids]
    assert mask.tolist() == [[1, 1, 1], [0, int(add_bos), 1]]
    assert adapter.tokenizer.padding_side == "right"
    assert adapter.tokenizer.truncation_side == "right"


def test_tokenizer_native_limit_keeps_prompt_end_and_bos():
    adapter = make_adapter(add_bos=True)
    tokens, masks = adapter.tok_batch_encode([PROMPT], truncation=True)
    assert tokens.tolist() == [[2, 3, 6, 7, 8, 9]]
    assert masks.tolist() == [[1, 1, 1, 1, 1, 1]]


def test_tokenizer_settings_restored_if_encoding_fails():
    adapter = make_adapter()
    with pytest.raises((TypeError, ValueError)):
        adapter.tok_batch_encode([None], truncation=True)
    assert adapter.tokenizer.padding_side == "right"
    assert adapter.tokenizer.truncation_side == "right"
