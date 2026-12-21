from types import SimpleNamespace
from unittest.mock import Mock

import pytest


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from lm_eval.api.instance import Instance
from lm_eval.api.registry import get_model


def test_mistral3_scores_text_as_causal_lm(monkeypatch):
    """Exercise the registered adapter with a local tokenizer and mocked weights."""
    unknown, padding, bos = "[UNK]", "[PAD]", "[BOS]"
    vocabulary = {unknown: 0, padding: 1, "context": 2, "yes": 3, "no": 4, bos: 5}
    tokenizer_backend = Tokenizer(WordLevel(vocabulary, unk_token=unknown))
    tokenizer_backend.pre_tokenizer = Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        unk_token=unknown,
        pad_token=padding,
        bos_token=bos,
    )
    config = transformers.PretrainedConfig(is_encoder_decoder=True)
    config_loader = Mock(return_value=config)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", config_loader)

    logits = torch.tensor([0.0, 0.0, 0.0, 2.0, 1.0, 0.0])

    def forward(input_ids):
        assert not torch.is_grad_enabled()
        assert input_ids.device.type == "cpu"
        assert input_ids.tolist() == [[vocabulary["context"]]]
        return SimpleNamespace(logits=logits.expand(*input_ids.shape, -1))

    load_weights = Mock(return_value=Mock(side_effect=forward))
    # Replace the loader without triggering Transformers' lazy model import.
    monkeypatch.setitem(
        vars(transformers),
        "Mistral3ForConditionalGeneration",
        SimpleNamespace(from_pretrained=load_weights),
    )

    model = get_model("hf-mistral3")(
        pretrained="local-test-model",
        revision="test-revision",
        tokenizer=tokenizer,
        device="cpu",
        batch_size=1,
        max_length=16,
    )
    config_loader.assert_called_once()
    load_weights.assert_called_once()
    assert load_weights.call_args.args == ("local-test-model",)
    assert load_weights.call_args.kwargs["revision"] == "test-revision"
    assert model.backend == "causal"

    results = model.loglikelihood(
        [
            Instance("loglikelihood", {}, ("context", " yes"), 0),
            Instance("loglikelihood", {}, ("context", " no"), 1),
        ],
        disable_tqdm=True,
    )

    scores, greedy = zip(*results, strict=True)
    expected = logits.log_softmax(dim=-1)[[vocabulary["yes"], vocabulary["no"]]]
    assert scores == pytest.approx(expected.tolist())
    assert greedy == (True, False)
