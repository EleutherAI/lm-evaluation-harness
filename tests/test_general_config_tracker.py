import json
from pathlib import Path

import pytest

from lm_eval.loggers.evaluation_tracker import EvaluationTracker, GeneralConfigTracker


@pytest.mark.parametrize(
    ("model_args", "expected"),
    [
        ("pretrained=meta-llama/Llama-3-8B,use_peft=False", "meta-llama/Llama-3-8B"),
        ("ca_cert_path=/etc/ssl/cert.pem,path=/models/nemo.nemo", "/models/nemo.nemo"),
        ("tokenizer_model=/tok/sp.model,model=llama-3-8b", "llama-3-8b"),
        ("load=/path/to/ckpt,tokenizer_model=/path/to/tokenizer.model", None),
        (
            "lora_delta=/models/d,pretrained=EleutherAI/pythia-70m",
            "EleutherAI/pythia-70m",
        ),
        (
            "steer_path=/models/s.pt,pretrained=EleutherAI/pythia-160m",
            "EleutherAI/pythia-160m",
        ),
        ("search_engine=custom,engine=vllm-local", "vllm-local"),
        (
            "base_url=https://api.example.com/v1?model=proxy,model=llama-3-8b",
            "llama-3-8b",
        ),
        (
            'pretrained=org/model,chat_template_args={"peft":"adapter"}',
            "org/model",
        ),
        (
            'pretrained=org/model,chat_template_args={"peft=bad":1}',
            "org/model",
        ),
    ],
)
def test_get_model_name_matches_exact_top_level_keys(model_args, expected):
    assert GeneralConfigTracker._get_model_name(model_args) == expected


@pytest.mark.parametrize(
    ("model_args", "expected"),
    [
        ("pretrained=org/base,peft=org/lora", "org/lora"),
        ({"pretrained": "org/base", "peft": "org/lora"}, "org/lora"),
        ("pretrained=org/base,delta=org/delta", "org/delta"),
        ({"delta": "org/delta", "pretrained": "org/base"}, "org/delta"),
        ("model=llama-3-8b,path=/models/x,engine=api", "llama-3-8b"),
        ("path=/models/model.nemo,engine=nemo", "/models/model.nemo"),
        ("engine=custom-engine", "custom-engine"),
        ("pretrained=org/first,pretrained=org/second", "org/second"),
    ],
)
def test_get_model_name_preserves_priority_order(model_args, expected):
    assert GeneralConfigTracker._get_model_name(model_args) == expected


@pytest.mark.parametrize(
    ("model_args", "expected"),
    [
        (
            '{"pretrained": "EleutherAI/pythia-70m", "dtype": "auto"}',
            "EleutherAI/pythia-70m",
        ),
        (
            '{"peft": null, "pretrained": "EleutherAI/pythia-70m"}',
            "EleutherAI/pythia-70m",
        ),
        ('{"peft": "", "model": "llama-3-8b"}', "llama-3-8b"),
        ('{"bad": json', None),
        ("[1, 2, 3]", None),
    ],
)
def test_get_model_name_supports_json_object_strings(model_args, expected):
    assert GeneralConfigTracker._get_model_name(model_args) == expected


@pytest.mark.parametrize(
    ("model_args", "expected"),
    [
        (
            {"peft": None, "pretrained": "EleutherAI/pythia-70m"},
            "EleutherAI/pythia-70m",
        ),
        (
            {"peft": "", "delta": "   ", "pretrained": "EleutherAI/pythia-70m"},
            "EleutherAI/pythia-70m",
        ),
        ({"peft": None, "delta": ""}, None),
        ("peft=None,pretrained=EleutherAI/pythia-70m", "EleutherAI/pythia-70m"),
        ("peft=,delta=none,pretrained=EleutherAI/pythia-70m", "EleutherAI/pythia-70m"),
        ("peft=None", None),
        (None, None),
        ("", None),
        ("   ", None),
        ({}, None),
    ],
)
def test_get_model_name_skips_unset_higher_priority_values(model_args, expected):
    assert GeneralConfigTracker._get_model_name(model_args) == expected


@pytest.mark.parametrize(
    ("model_args", "expected"),
    [
        ('pretrained="org/my,model",dtype=float16', "org/my,model"),
        ("pretrained='org/my-model',dtype=float16", "org/my-model"),
        ("dtype=float16, pretrained = EleutherAI/pythia-70m ", "EleutherAI/pythia-70m"),
        ("pretrained=/data/alice's_model,dtype=float16", "/data/alice's_model"),
        ({"pretrained": Path("/models/llama")}, str(Path("/models/llama"))),
        ('peft="None",pretrained=org/base', "None"),
    ],
)
def test_get_model_name_handles_quotes_whitespace_and_non_str_values(
    model_args, expected
):
    assert GeneralConfigTracker._get_model_name(model_args) == expected


def test_evaluation_tracker_saves_under_resolved_model_name_dir(tmp_path):
    tracker = EvaluationTracker(output_path=str(tmp_path))
    tracker.general_config_tracker.log_experiment_args(
        model_source="hf",
        model_args="pretrained=meta-llama/Llama-3-8B,use_peft=False",
        system_instruction=None,
        chat_template=None,
        fewshot_as_multiturn=False,
    )

    assert tracker.general_config_tracker.model_name == "meta-llama/Llama-3-8B"
    assert (
        tracker.general_config_tracker.model_name_sanitized == "meta-llama__Llama-3-8B"
    )

    tracker.save_results_aggregated({"results": {}})

    model_dir = tmp_path / "meta-llama__Llama-3-8B"
    saved_files = list(model_dir.glob("results_*.json"))
    assert len(saved_files) == 1
    saved = json.loads(saved_files[0].read_text(encoding="utf-8"))
    assert saved["model_name"] == "meta-llama/Llama-3-8B"
    assert saved["model_name_sanitized"] == "meta-llama__Llama-3-8B"
