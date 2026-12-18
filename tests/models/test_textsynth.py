from unittest.mock import Mock

from lm_eval.api.instance import Instance
from lm_eval.models import textsynth


def test_generate_until_uses_instance_arguments(monkeypatch):
    monkeypatch.setenv("TEXTSYNTH_API_SECRET_KEY", "test-key")
    post = Mock()
    post.return_value.json.return_value = {"text": "a short answer"}
    monkeypatch.setattr(textsynth._requests, "post", post)
    model = textsynth.TextSynthLM(engine="test-engine")
    request = Instance(
        request_type="generate_until",
        doc={},
        arguments=("A question", {"until": ["\n"]}),
        idx=0,
    )

    assert model.generate_until([request], disable_tqdm=True) == ["a short answer"]
    post.assert_called_once_with(
        url="https://api.textsynth.com/v1/engines/test-engine/completions",
        headers={"Authorization": "Bearer test-key"},
        json={
            "prompt": "A question",
            "max_tokens": 256,
            "top_k": 1,
            "stop": ["\n"],
        },
    )


def test_loglikelihood_uses_instance_arguments(monkeypatch):
    monkeypatch.setenv("TEXTSYNTH_API_SECRET_KEY", "test-key")
    post = Mock()
    post.return_value.json.return_value = {"logprob": -1.25, "is_greedy": False}
    monkeypatch.setattr(textsynth._requests, "post", post)
    model = textsynth.TextSynthLM(engine="test-engine")
    request = Instance(
        request_type="loglikelihood",
        doc={},
        arguments=("The answer is", " four"),
        idx=0,
    )

    assert model.loglikelihood([request], disable_tqdm=True) == [(-1.25, False)]
    post.assert_called_once_with(
        url="https://api.textsynth.com/v1/engines/test-engine/logprob",
        headers={"Authorization": "Bearer test-key"},
        json={"context": "The answer is", "continuation": " four"},
    )
