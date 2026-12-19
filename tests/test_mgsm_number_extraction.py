from pathlib import Path

import pytest
import yaml

from lm_eval.api.instance import Instance
from lm_eval.filters import build_filter_ensemble


@pytest.mark.parametrize(("lang", "prefix"), [("fr", "La réponse est"), ("ru", "Ответ —")])
@pytest.mark.parametrize(
    ("number", "strict", "flexible"),
    [
        ("70\u202f000", "70000", "70000"),
        ("70\u00a0000", "70000", "70000"),
        ("70 000", "70", "000"),
        ("12 345", "12", "345"),
        ("70\u202f12", "70", "12"),
        ("-1\u202f234\u202f567", "-1234567", "-1234567"),
        ("70000", "70000", "70000"),
        ("70 12", "70", "12"),
        ("70\n000", "70", "000"),
    ],
)
def test_mgsm_native_number_extraction(lang, prefix, number, strict, flexible):
    task_dir = Path(__file__).resolve().parents[1] / "lm_eval/tasks/mgsm/native_cot"
    config = yaml.safe_load((task_dir / f"mgsm_native_cot_{lang}.yaml").read_text())
    expected = {"strict-match": strict, "flexible-extract": flexible}
    for pipeline in config["filter_list"]:
        steps = [
            (step["function"], {k: v for k, v in step.items() if k != "function"})
            for step in pipeline["filter"]
        ]
        ensemble = build_filter_ensemble(pipeline["name"], steps)
        instance = Instance("generate_until", {}, (), 0, resps=[f"{prefix} {number}"])
        ensemble.apply([instance])
        assert instance.filtered_resps[pipeline["name"]] == expected[pipeline["name"]]
