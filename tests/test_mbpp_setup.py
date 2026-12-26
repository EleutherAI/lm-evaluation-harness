"""Render the actual MBPP targets without importing or running the code evaluator."""

from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.utils import apply_template


MBPP = Path(__file__).parents[1] / "lm_eval" / "tasks" / "mbpp"
TESTS = ["assert f(a) == 1", "assert f(b) == 2", "assert f(c) == 3"]


@pytest.mark.parametrize("task", ["mbpp", "mbpp_instruct"])
def test_setup_precedes_assertions_in_target_only(task):
    config = load_yaml(MBPP / f"{task}.yaml", resolve_func=False)
    setup = "a = 1\nb = 2\nc = 3"
    doc = {"text": "Return the input.", "test_list": TESTS, "test_setup_code": setup}

    assert apply_template(config["doc_to_target"], doc) == "\n".join([setup, *TESTS])
    assert setup not in apply_template(config["doc_to_text"], doc)


@pytest.mark.parametrize("task", ["mbpp", "mbpp_instruct", "mbpp_plus"])
@pytest.mark.parametrize(
    "extra", [{}, {"test_setup_code": ""}], ids=["missing", "empty"]
)
def test_assertions_unchanged_without_setup(task, extra):
    config = load_yaml(MBPP / f"{task}.yaml", resolve_func=False)

    target = apply_template(config["doc_to_target"], {"test_list": TESTS, **extra})

    assert target == "\n".join(TESTS)


@pytest.mark.parametrize("task, end", [("mbpp", "[DONE]"), ("mbpp_instruct", "```")])
def test_fewshot_target_still_contains_only_the_solution(task, end):
    config = load_yaml(MBPP / f"{task}.yaml", resolve_func=False)
    doc = {"is_fewshot": True, "code": "def f(x): return x", "test_setup_code": "a = 1"}

    assert apply_template(config["doc_to_target"], doc) == f"{doc['code']}\n{end}"
