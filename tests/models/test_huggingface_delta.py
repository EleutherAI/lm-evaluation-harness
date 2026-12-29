import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from lm_eval.models.huggingface import HFLM


@pytest.mark.parametrize("tied", [True, False])
def test_hf_delta_applied_once(tmp_path, tied):
    config = GPT2Config(
        vocab_size=8,
        bos_token_id=0,
        eos_token_id=0,
        n_positions=8,
        n_embd=8,
        n_layer=1,
        n_head=1,
        tie_word_embeddings=tied,
    )
    base = GPT2LMHeadModel(config)
    delta = GPT2LMHeadModel(config)
    base.save_pretrained(tmp_path / "base")
    delta.save_pretrained(tmp_path / "delta")

    lm = HFLM(
        pretrained=str(tmp_path / "base"),
        delta=str(tmp_path / "delta"),
        tokenizer=PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"x": 0}))
        ),
        device="cpu",
    )

    base_state, delta_state = base.state_dict(), delta.state_dict()
    for name, weight in lm.model.state_dict().items():
        torch.testing.assert_close(weight, base_state[name] + delta_state[name])


def test_delta_checks_tied_aliases():
    from lm_eval.models.huggingface import _apply_delta

    def tied_model():
        model = torch.nn.Module()
        model.register_buffer("left", torch.ones(2))
        model.register_buffer("right", model.left)
        return model

    delta = torch.nn.Module()
    delta.register_buffer("left", torch.ones(2))
    with pytest.raises(KeyError, match="right"):
        _apply_delta(tied_model(), delta)

    delta.register_buffer("right", torch.zeros(2))
    with pytest.raises(ValueError, match="left and right"):
        _apply_delta(tied_model(), delta)

    delta.right.copy_(delta.left)
    model = tied_model()
    _apply_delta(model, delta)
    torch.testing.assert_close(model.left, torch.full((2,), 2.0))
