import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from lm_eval.api.instance import Instance
from lm_eval.models.huggingface import HFLM


@pytest.fixture
def t5():
    pad, eos, unk = "<pad>", "</s>", "<unk>"
    vocab = {"word": 0, pad: 1, eos: 2, unk: 3, "word2": 4, "other": 5, "other2": 6}
    raw = Tokenizer(WordLevel(vocab=vocab, unk_token=unk))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token=pad, eos_token=eos, unk_token=unk
    )
    model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=len(vocab),
            d_model=8,
            d_ff=16,
            num_layers=1,
            num_heads=1,
            d_kv=8,
            decoder_start_token_id=tokenizer.pad_token_id,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    )
    # Tie the logits so greedy decoding always picks token 0 and never hits EOS.
    with torch.no_grad():
        model.lm_head.weight.zero_()
    return HFLM(pretrained=model, tokenizer=tokenizer, device="cpu", batch_size=2)


def test_seq2seq_budget_is_independent_of_encoder_padding(t5):
    requests = [
        Instance("generate_until", {}, (prompt, {"max_gen_toks": 2}), idx=0)
        for prompt in ["word", "word word word word word word"]
    ]
    assert t5.generate_until(requests[:1]) == ["word word"]
    assert t5.generate_until(requests) == ["word word", "word word"]


def test_seq2seq_stops_on_first_generated_token(t5):
    context, mask = t5.tok_batch_encode(["word word word word"])
    tokens = t5._model_generate(
        context, attention_mask=mask, max_length=8, stop=["word"]
    )
    assert tokens.tolist() == [[1, 0]]


def test_seq2seq_budget_with_decoder_prefix(t5):
    kwargs = {"max_gen_toks": 2, "decoder_input_ids": torch.tensor([[1, 0]])}
    request = Instance("generate_until", {}, ("word word word word", kwargs), idx=0)
    assert t5.generate_until([request]) == ["word word word"]


def test_seq2seq_beam_stop_only_finishes_matching_candidates(t5):
    def force_choices(input_ids, scores):
        scores.fill_(-1000)
        scores[:2, 0], scores[:2, 4] = -0.01, -5
        scores[2:, 5], scores[2:, 6] = -0.01, -5
        return scores

    kwargs = {
        "num_beams": 2,
        "max_gen_toks": 3,
        "until": ["word"],
        "logits_processor": [force_choices],
    }
    requests = [
        Instance("generate_until", {}, (" ".join(["word"] * n), kwargs), idx=0)
        for n in [6, 5]
    ]
    assert t5.generate_until(requests) == ["", "other other other"]
