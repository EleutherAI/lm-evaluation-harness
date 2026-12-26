"""Exercise the Instruct filter without loading code_eval or executing predictions."""

import runpy
from unittest.mock import Mock, patch

import pytest


@pytest.fixture(scope="module")
def build_predictions_instruct():
    # The task module loads and runs a code_eval smoke test at import time.
    with patch.dict("sys.modules", evaluate=Mock()):
        return runpy.run_module("lm_eval.tasks.humaneval.utils")[
            "build_predictions_instruct"
        ]


@pytest.mark.parametrize(
    "body",
    [
        '    return "~~~"',
        '    return "```"',
        '    return """start\n```\nend"""',
        '    return f"```{value}```"',
        "    # ``` is a Markdown fence\n    return value",
    ],
    ids=["plain", "string", "multiline", "f-string", "comment"],
)
def test_preserve_body_with_or_without_fence(build_predictions_instruct, body):
    prompt = "def f(value):\n"
    responses = [[body, body + "\n```\nExplanation"]]
    assert build_predictions_instruct(responses, [{"prompt": prompt}]) == [
        [prompt + body, prompt + body + "\n"]
    ]


@pytest.mark.parametrize("separator", ["", "\n  ", "\r\n"])
def test_keep_existing_fence_boundaries(build_predictions_instruct, separator):
    prompt = "def f():\n"
    body = "    return 42" + separator
    assert build_predictions_instruct([[body + "```"]], [{"prompt": prompt}]) == [
        [prompt + body]
    ]
