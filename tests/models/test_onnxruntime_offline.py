"""Exercise raw ONNX Runtime scoring without a runtime wheel or a model export."""

import json
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from lm_eval.api.instance import Instance
from lm_eval.api.registry import get_model


@pytest.mark.parametrize("with_position_ids", [True, False])
def test_raw_session_scores_continuation_with_empty_kv_cache(
    tmp_path, monkeypatch, with_position_ids
):
    unknown = "[UNK]"
    vocab = {unknown: 0, "prompt": 1, "first": 2, "second": 3}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token=unknown))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token=unknown
    ).save_pretrained(tmp_path)
    graph = tmp_path / "decoder.onnx"
    graph.touch()
    (tmp_path / "genai_config.json").write_text(
        json.dumps({"model": {"decoder": {"outputs": {"logits": "scores"}}}}),
        encoding="utf-8",
    )

    inputs = [
        SimpleNamespace(name="input_ids", type="tensor(int32)", shape=["batch", "seq"]),
        SimpleNamespace(
            name="attention_mask",
            type="tensor(int64)",
            shape=[1, "total_sequence_length"],
        ),
        SimpleNamespace(
            name="past_key_values.0.key",
            type="tensor(float16)",
            shape=["batch_size", 2, "past_sequence_length", 4],
        ),
        SimpleNamespace(
            name="past_key_values.0.value",
            type="tensor(float16)",
            shape=["batch_size", 2, "past_sequence_length", 4],
        ),
    ]
    if with_position_ids:
        inputs.append(
            SimpleNamespace(name="position_ids", type="tensor(int64)", shape=[1, "seq"])
        )

    logits = np.zeros((1, 3, len(vocab)), dtype=np.float16)
    logits[0, 0, vocab["first"]] = 2
    logits[0, 1, vocab["second"]] = 2
    providers = ["CPUExecutionProvider"]
    session = SimpleNamespace(
        get_inputs=lambda: inputs,
        get_outputs=lambda: [
            SimpleNamespace(name="logits"),
            SimpleNamespace(name="scores"),
        ],
        get_providers=lambda: providers,
        run=Mock(return_value=[logits]),
    )
    ort = ModuleType("onnxruntime")
    ort.__spec__ = ModuleSpec(ort.__name__, loader=None)
    ort.__version__ = "test"
    ort.InferenceSession = Mock(return_value=session)
    ort.SessionOptions = object
    ort.get_available_providers = lambda: providers
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    model = get_model("onnxruntime")(pretrained=str(graph), execution_provider="cpu")
    request = Instance(
        request_type="loglikelihood",
        doc={},
        arguments=("prompt", " first second"),
        idx=0,
    )
    [(score, greedy)] = model.loglikelihood([request], disable_tqdm=True)

    assert greedy is True
    assert score == pytest.approx(2 * (2 - np.log(np.exp(2) + len(vocab) - 1)))
    session.run.assert_called_once()
    outputs, feeds = session.run.call_args.args
    assert outputs == ["scores"]
    expected = {
        "input_ids": np.array([[1, 2, 3]], dtype=np.int32),
        "attention_mask": np.ones((1, 3), dtype=np.int64),
        "past_key_values.0.key": np.empty((1, 2, 0, 4), dtype=np.float16),
        "past_key_values.0.value": np.empty((1, 2, 0, 4), dtype=np.float16),
    }
    if with_position_ids:
        expected["position_ids"] = np.array([[0, 1, 2]], dtype=np.int64)
    assert feeds.keys() == expected.keys()
    for name, values in expected.items():
        assert feeds[name].dtype == values.dtype
        np.testing.assert_array_equal(feeds[name], values)
