"""Exercise vision-language batching without a GPU or model weights."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

import lm_eval.models
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import Registry


def _load_vlm():
    # Keep the optional imports and the classes they register local to this test.
    stubs = {
        "ray": Mock(),
        "transformers": Mock(),
        "vllm": Mock(TextPrompt=dict, SamplingParams=SimpleNamespace),
        "vllm.lora.request": Mock(),
        "vllm.renderers.hf": Mock(),
        "vllm.tokenizers": Mock(),
    }
    with (
        patch.dict(sys.modules, stubs),
        patch.dict(vars(lm_eval.models)),
        patch("lm_eval.api.registry.model_registry", Registry("model")),
        patch("importlib.metadata.version", return_value="0.18.0"),
    ):
        sys.modules.pop("lm_eval.models.vllm_causallms", None)
        sys.modules.pop("lm_eval.models.vllm_vlms", None)
        from lm_eval.models.vllm_vlms import VLLM_VLM

    return VLLM_VLM


def test_generate_until_keeps_images_with_prompts_across_batches():
    vlm = _load_vlm()
    lm = vlm.__new__(vlm)
    LM.__init__(lm)
    lm.batch_size = 2
    lm.data_parallel_size = 1
    lm.lora_request = None
    lm._max_length = 128
    lm._max_gen_toks = 8
    lm.image_width = lm.image_height = lm.image_max_side = None
    lm.max_images = 2
    lm.chat_applied = False
    lm.tok_encode = str.split
    lm.tokenizer = Mock(eos_token_id=0)
    lm.tokenizer.decode.return_value = "</s>"

    def request(prompt, budget, *pixels):
        images = [Image.new("L", (1, 1), value) for value in pixels]
        args = (prompt, {"max_gen_toks": budget}, {"visual": images})
        return Instance("generate_until", doc={}, arguments=args, idx=0)

    batches = []

    def generate(inputs, sampling_params, **kwargs):
        batches.append((sampling_params.max_tokens, [x["prompt"] for x in inputs]))
        # Echo the pixel values so any image swap is visible in the answers.
        outputs = []
        for item in inputs:
            images = item["multi_modal_data"]["image"]
            text = ",".join(str(img.getpixel((0, 0))) for img in images)
            outputs.append(SimpleNamespace(outputs=[SimpleNamespace(text=text)]))
        return outputs

    lm.model = SimpleNamespace(generate=generate)
    short = "Describe <image>"
    long = "Compare <image> with <image>"
    requests = [
        request(short, 8, 10),
        request(long, 4, 20, 21),
        request(long, 8, 30, 40),
    ]

    assert lm.generate_until(requests, disable_tqdm=True) == ["10", "20,21", "30,40"]
    assert sorted(batches) == [(4, [long]), (8, [long, short])]
