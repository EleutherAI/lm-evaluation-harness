"""Check the generated assertion as Python syntax without executing predictions."""

import ast

import pytest

from lm_eval.tasks.cruxeval.utils import (
    build_predictions_input,
    build_predictions_input_cot,
)


@pytest.mark.parametrize(
    "argument",
    ['"abc"', '"a#b"', '"a)b"', '"""a\nb"""', r'"a\"b"', '"a=="'],
    ids=["control", "hash", "parenthesis", "multiline", "escaped-quote", "equals"],
)
@pytest.mark.parametrize("cot", [False, True], ids=["direct", "cot"])
def test_input_string_literals(argument, cot):
    doc = {"code": "def f(s): return len(s)", "output": "3"}
    assertion = f"assert f({argument}) == 3"
    answer = f"[ANSWER]\n{assertion}\n[/ANSWER]" if cot else assertion
    build = build_predictions_input_cot if cot else build_predictions_input

    [[actual]] = build([[answer]], [doc])

    expected = f"{doc['code']}\n{assertion}"
    assert ast.dump(ast.parse(actual)) == ast.dump(ast.parse(expected))


def test_input_keeps_reference_output_and_ignores_trailing_comment():
    doc = {"code": "def f(a, b): return a + b", "output": "6"}
    answer = "assert f(1, (2 + 3)) == 99  # ignore the model's proposed output"

    [[actual]] = build_predictions_input([[answer]], [doc])

    expected = f"{doc['code']}\nassert f(1, 2 + 3) == 6"
    assert ast.dump(ast.parse(actual)) == ast.dump(ast.parse(expected))


@pytest.mark.parametrize(
    ("answer", "expected", "output"),
    [
        ('f(\t"a#b")', 'f("a#b")', "3"),
        ('f("assert f(3)")', 'f("assert f(3)")', "11"),
        ("assert f(\n    3  # ignore ) here\n) == 3", "f(3)", "3"),
        ("assert f(3", "f(3)", "3"),
        ("f(1) + f(2)", "f(1) + f(2)", "3"),
    ],
    ids=["bare-call", "quoted-assert", "inline-comment", "incomplete", "expression"],
)
def test_input_call_boundaries(answer, expected, output):
    doc = {
        "code": "def f(x): return len(x) if isinstance(x, str) else x",
        "output": output,
    }

    [[actual]] = build_predictions_input([[answer]], [doc])

    program = f"{doc['code']}\nassert {expected} == {output}"
    assert ast.dump(ast.parse(actual)) == ast.dump(ast.parse(program))
