"""Mixed text and image requests share one generate_until call across tasks."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.models.hf_vlms import HFMultimodalLM


class _EchoVLM(HFMultimodalLM):
    """Echo the last word of a text prompt or the pixel value of an image."""

    def __init__(self, batch_size):
        LM.__init__(self)
        self._device = torch.device("cpu")
        self.backend = "causal"
        self.batch_size_per_gpu = batch_size
        self._max_length = 32
        self.truncation = False
        self.think_end_token = None
        self.image_width = self.image_height = self.image_max_side = None
        self.tokenizer = SimpleNamespace(eos_token_id=0)

    def tok_encode(self, string):
        return string.split()

    def tok_decode(self, tokens, **kwargs):
        return "<eos>" if tokens == 0 else str(tokens[0])

    def tok_batch_encode(self, strings, **kwargs):
        ids = torch.tensor([[int(s.split()[-1])] for s in strings])
        return ids, torch.ones_like(ids)

    def tok_batch_multimodal_encode(self, strings, images, **kwargs):
        return {
            "input_ids": torch.tensor([[row[0].getpixel((0, 0))] for row in images])
        }

    def _model_generate(self, context, **kwargs):
        return torch.cat([context, context], dim=1)

    def _model_multimodal_generate(self, inputs, **kwargs):
        return self._model_generate(inputs["input_ids"])


@pytest.mark.parametrize(("batch_size", "until"), [(1, "!"), (2, ["!"])])
@pytest.mark.parametrize("image_first", [False, True])
def test_generate_until_restores_mixed_request_order(batch_size, until, image_first):
    def request(prompt, pixel=None):
        args = (prompt, {"max_gen_toks": 1, "until": until})
        if pixel is not None:
            args += ({"visual": [Image.new("L", (1, 1), pixel)]},)
        return Instance("generate_until", {}, args, 0)

    repeated = request("text 1")
    requests = [
        repeated,
        request("<image>", 2),
        request("longer text 3"),
        request("longer prompt <image>", 4),
        repeated,
        request("<image>", 5),
    ]
    expected = ["1", "2", "3", "4", "1", "5"]
    if image_first:
        requests.reverse()
        expected.reverse()

    lm = _EchoVLM(batch_size)
    assert lm.generate_until(requests, disable_tqdm=True) == expected
