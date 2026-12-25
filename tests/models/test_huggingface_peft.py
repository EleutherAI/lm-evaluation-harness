import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from lm_eval.models.huggingface import HFLM


peft = pytest.importorskip("peft")

VOCAB_SIZE = 128


@pytest.fixture(scope="module")
def base_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("base")
    config = Qwen2Config(
        vocab_size=VOCAB_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    Qwen2ForCausalLM(config).save_pretrained(path)
    return str(path)


@pytest.mark.parametrize(
    "tokenizer_size, resized, lora_kwargs",
    [
        (100, False, {"modules_to_save": ["lm_head"]}),
        (100, False, {"target_modules": ["q_proj", "embed_tokens"]}),
        (100, True, {"modules_to_save": ["lm_head"]}),
        (140, True, {"modules_to_save": ["lm_head", "embed_tokens"]}),
    ],
    ids=["padded-head", "padded-embedding-lora", "shrunk-head", "added-tokens"],
)
def test_adapter_loads_at_the_vocab_size_it_was_trained_with(
    base_model, tmp_path, tokenizer_size, resized, lora_kwargs
):
    model = AutoModelForCausalLM.from_pretrained(base_model)
    if resized:
        model.resize_token_embeddings(tokenizer_size)
    lora_kwargs = {"target_modules": ["q_proj"], **lora_kwargs}
    trained = peft.get_peft_model(
        model, peft.LoraConfig(r=2, task_type="CAUSAL_LM", **lora_kwargs)
    )
    with torch.no_grad():
        for param in trained.parameters():
            if param.requires_grad:
                param.add_(0.1)
    trained.save_pretrained(tmp_path)

    vocab = {f"w{i}": i for i in range(tokenizer_size)}
    special_tokens = {"unk_token": "w0", "eos_token": "w1", "pad_token": "w2"}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab)), **special_tokens
    )
    lm = HFLM(
        pretrained=base_model,
        peft=str(tmp_path),
        tokenizer=tokenizer,
        device="cpu",
        dtype="float32",
    )

    input_ids = torch.tensor([[3, 4, 5, 6]])
    torch.testing.assert_close(lm.model(input_ids).logits, trained(input_ids).logits)
