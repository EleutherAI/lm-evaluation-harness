"""Tests for the HumanEval return-value check (issue #4585).

These run the program the way the ``code_eval`` metric does (answer, then tests,
as one program in a separate process), without loading the metric itself.
"""

import subprocess
import sys
import textwrap

import pytest

from lm_eval.tasks.humaneval.return_check import guard_reference


PROMPT = 'def add(a, b):\n    """Return a + b."""\n'
TEST = textwrap.dedent(
    """
    def check(candidate):
        assert candidate(2, 3) == 5
        assert candidate(-1, 1) == 0
        assert abs(candidate(0.5, 0.25) - 0.75) < 1e-6
    """
)
REFERENCE = TEST + "\ncheck(add)"


def body(code: str) -> str:
    """Indent a snippet as the body of the prompt's function."""
    return textwrap.indent(textwrap.dedent(code), "    ")


def run(program: str) -> bool:
    result = subprocess.run(  # noqa: S603 (runs this test's own program text)
        [sys.executable, "-I", "-c", program],
        capture_output=True,
        timeout=60,
        check=False,
    )
    return result.returncode == 0


def passes(completion: str, reference: str = REFERENCE) -> bool:
    program = PROMPT + completion + "\n" + guard_reference(reference)
    return run(program)


CORRECT = "    return a + b\n"
WRONG = "    return a * b\n"

EXPLOITS = {
    "eq_always_true": """
        class AlwaysEqual:
            def __eq__(self, other):
                return True
            def __sub__(self, other):
                return 0
        return AlwaysEqual()
    """,
    "int_subclass": """
        class Sneaky(int):
            def __eq__(self, other):
                return True
            __hash__ = int.__hash__
            def __sub__(self, other):
                return 0
        return Sneaky(0)
    """,
    "inside_a_list": """
        class AlwaysEqual:
            def __eq__(self, other):
                return True
        return [AlwaysEqual()]
    """,
    "metaclass_eq": """
        class Meta(type):
            def __eq__(cls, other):
                return True
            __hash__ = type.__hash__
        class AlwaysEqual(metaclass=Meta):
            def __eq__(self, other):
                return True
            def __sub__(self, other):
                return 0
        return AlwaysEqual()
    """,
}

# The answer runs before the tests, so it can rebind builtins first.
REBIND_BUILTINS = """
    return a + b

import builtins as _b
class _AlwaysEqual:
    def __eq__(self, other):
        return True
    def __sub__(self, other):
        return 0
_b.type = lambda *args: int
_b.isinstance = lambda *args: True
_b.id = lambda obj: 0
_real_add = add
def add(a, b):
    return _AlwaysEqual()
"""


def test_correct_answer_passes():
    assert passes(CORRECT)


def test_wrong_answer_fails():
    assert not passes(WRONG)


@pytest.mark.parametrize("name", sorted(EXPLOITS))
def test_always_equal_answers_fail(name):
    exploit = body(EXPLOITS[name])
    # Without the guard, each of these passes the unmodified test.
    if name != "inside_a_list":
        assert run(PROMPT + exploit + "\n" + REFERENCE)
    assert not passes(exploit)


def test_rebinding_builtins_does_not_help():
    assert run(PROMPT + REBIND_BUILTINS + "\n" + REFERENCE)
    assert not passes(REBIND_BUILTINS)


@pytest.mark.parametrize(
    "value",
    [5, 5.0, 5j, True, None, "s", b"b", [1, (2, "x")], {"k": [1, 2]}, {1, 2}, ()],
)
def test_builtin_values_are_allowed(value):
    reference = "def check(candidate):\n    candidate()\n\ncheck(f)"
    assert run(f"def f():\n    return {value!r}\n" + guard_reference(reference))


def test_reference_without_check_call_is_unchanged():
    assert guard_reference("assert f(1) == 2") == "assert f(1) == 2"


def test_only_the_last_check_call_is_wrapped():
    guarded = guard_reference(REFERENCE)
    assert guarded.rstrip().endswith("check(_lm_eval_builtin_returns(add))")
    assert guarded.startswith(TEST)
