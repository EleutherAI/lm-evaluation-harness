"""The text generated for a request must not depend on the other rows of its batch.

A scripted model and an in-memory tokenizer are used, so nothing is downloaded.
"""

from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutputWithPast

from lm_eval.api.instance import Instance
from lm_eval.models import utils_hf
from lm_eval.models.hf_vlms import HFMultimodalLM
from lm_eval.models.huggingface import HFLM
from lm_eval.models.optimum_habana import HabanaLM


UNK = "<unk>"
SPECIAL = ["<pad>", UNK, "<|endoftext|>", "<|im_end|>", "<|start|>", "<|end|>"]
WORDS = ["short", "long", "a", "b", "42", "7", "user", "STOP", "more", "text"]
VOCAB = {token: i for i, token in enumerate(SPECIAL + WORDS)}


class ScriptedModel(GPT2LMHeadModel):
    """Answers `short` with `42` and `long` with `a <unk> b 7`, then the stop, then more text."""

    def __init__(self, stop: str, eos_token_id: int | None):
        super().__init__(
            GPT2Config(
                vocab_size=len(VOCAB),
                n_embd=4,
                n_layer=1,
                n_head=1,
                n_positions=64,
                bos_token_id=None,
                eos_token_id=eos_token_id,
            )
        )
        self.next_token = torch.full((len(VOCAB),), VOCAB["more"])
        for script in (f"short 42 {stop} more text", f"long a <unk> b 7 {stop}"):
            ids = [VOCAB[token] for token in script.split()]
            self.next_token[ids[:-1]] = torch.tensor(ids[1:])

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        logits = torch.nn.functional.one_hot(self.next_token[input_ids], len(VOCAB))
        return CausalLMOutputWithPast(logits=logits.float())


class ScriptedVLM(HFMultimodalLM):
    """The generation path for image requests, with a tokenizer instead of a processor."""

    _create_tokenizer = HFLM._create_tokenizer

    def __init__(self, **kwargs):
        super().__init__(image_string="<image>", **kwargs)

    def tok_batch_multimodal_encode(self, strings, images, **kwargs):
        return self.tokenizer(strings, padding=True, return_tensors="pt")


def make_tokenizer(eos: str, pad: str) -> PreTrainedTokenizerFast:
    backend = Tokenizer(WordLevel(VOCAB, unk_token=UNK))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.add_special_tokens(SPECIAL)
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token=eos, pad_token=pad, padding_side="left"
    )


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("model_class", [HFLM, ScriptedVLM])
@pytest.mark.parametrize(
    "stop, tokenizer_eos, model_eos, pad",
    [
        ("<|im_end|>", "<|im_end|>", "<|endoftext|>", "<pad>"),
        ("<|im_end|>", "<|im_end|>", None, "<pad>"),
        ("<|im_end|>", "<|im_end|>", None, "<|im_end|>"),
        ("<|im_end|>", "<|im_end|>", "<|im_end|>", "<|im_end|>"),
        ("<|im_end|>", "<|endoftext|>", "<|endoftext|>", "<pad>"),
        ("<|start|> user <|end|>", "<|endoftext|>", "<|endoftext|>", "<pad>"),
        ("STOP", "<|endoftext|>", "<|endoftext|>", "<pad>"),
    ],
    ids=[
        "eos_differs_from_generation_config",
        "eos_missing_in_generation_config",
        "eos_is_pad_token",
        "eos_known_to_generation_config",
        "special_token_other_than_eos",
        "several_special_tokens",
        "ordinary_text",
    ],
)
def test_generate_until_ends_each_row_at_its_own_stop(
    batch_size, model_class, stop, tokenizer_eos, model_eos, pad
):
    lm = model_class(
        pretrained=ScriptedModel(stop, VOCAB.get(model_eos)),
        tokenizer=make_tokenizer(tokenizer_eos, pad),
        batch_size=batch_size,
        device="cpu",
    )
    gen_kwargs = {"until": ["Question:", stop], "max_gen_toks": 12}
    extra_args = ({"visual": []},) if model_class is ScriptedVLM else ()
    requests = [
        Instance("generate_until", {}, (prompt, gen_kwargs, *extra_args), i)
        for i, prompt in enumerate(["short", "long"])
    ]
    responses = lm.generate_until(requests, disable_tqdm=True)
    assert [response.strip() for response in responses] == ["42", "a b 7"]


def test_ordinary_text_stop_is_not_cut_on_token_ids():
    """It may occur inside a reasoning trace, which is removed from the text first."""
    tokenizer = make_tokenizer("<|im_end|>", "<pad>")
    tokens = tokenizer.encode("a STOP b <|im_end|> more")
    stops = ["STOP", "<|im_end|>"]
    kept = utils_hf.truncate_at_special_stop(tokens, stops, tokenizer)
    assert kept == tokenizer.encode("a STOP b")


def test_habana_output_has_no_bucket_padding():
    """Callers take everything after the context as generated text."""

    def generate(input_ids, **kwargs):
        return torch.cat([input_ids, torch.tensor([[7, 8]])], dim=1)

    lm = SimpleNamespace(
        lazy_mode=True,
        find_bucket=lambda length: 4,
        device="cpu",
        mixed_precision_dtype=None,
        tokenizer=SimpleNamespace(pad_token_id=0),
        model=SimpleNamespace(generate=generate),
    )
    output = HabanaLM._model_generate(
        lm,
        torch.tensor([[5, 6]]),
        max_length=4,
        stop=[],
        attention_mask=torch.ones(1, 2),
    )
    assert output.tolist() == [[5, 6, 7, 8]]


@pytest.mark.parametrize("more", ["", " more"])
def test_overlapping_stops_cut_at_the_earliest_start(more):
    tokenizer = make_tokenizer("<|endoftext|>", "<pad>")
    header = "<|start|> user <|end|>"
    ids = tokenizer.encode(f"42 {header}{more}")
    for stops in (["<|end|>", header], [header, "<|end|>"]):
        kept = utils_hf.truncate_at_special_stop(ids, stops, tokenizer)
        assert tokenizer.decode(kept) == "42", stops
