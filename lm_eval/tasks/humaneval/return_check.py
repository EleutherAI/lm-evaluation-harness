"""Fail HumanEval answers whose return values aren't plain built-in data.

HumanEval's tests compare the candidate's return value with ``==``, with that value
on the left (``assert candidate(x) == expected``). An answer that returns an object
whose ``__eq__`` always says True therefore passes every such assert (see #4585).
Swapping the sides doesn't help, because Python falls back to the reflected
``__eq__`` of the right operand.

``guard_reference`` rewrites the final ``check(entry_point)`` call so that the
candidate is wrapped before the tests run. The wrapper raises ``TypeError`` (which
fails the test) when a call returns anything other than exact built-in scalars,
or lists, tuples, sets and dicts made only of them.

The wrapper takes every type it trusts from literals rather than from names such
as ``int`` or ``type``, since the answer runs first and can rebind those names.
"""

import re


GUARD_SOURCE = """
def _lm_eval_builtin_returns(_fn):
    _type = ().__class__.__class__
    _list, _tuple, _set, _dict = [].__class__, ().__class__, {0}.__class__, {}.__class__
    _scalars = (True.__class__, (0).__class__, (0.0).__class__, (0j).__class__,
                "".__class__, b"".__class__, None.__class__)
    _containers = (_list, _tuple, _set, _dict)

    def _is_one_of(t, types):
        for allowed in types:
            if t is allowed:
                return True
        return False

    def _check(value):
        stack, budget = [value], 1000000
        while stack:
            budget -= 1
            if budget < 0:
                raise TypeError("candidate returned too large or cyclic a value")
            item = stack.pop()
            t = _type(item)
            if _is_one_of(t, _scalars):
                continue
            if not _is_one_of(t, _containers):
                raise TypeError("candidate returned a value that is not built-in data")
            if t is _dict:
                stack.extend(_dict.keys(item))
                stack.extend(_dict.values(item))
            else:
                stack.extend(_list(item))
        return value

    def candidate(*args, **kwargs):
        return _check(_fn(*args, **kwargs))

    return candidate
"""

_CHECK_CALL = re.compile(r"^check\((\w+)\)\s*$", re.MULTILINE)


def guard_reference(reference: str) -> str:
    """Wrap the entry point passed to ``check`` in the trailing ``check(...)`` call."""
    calls = list(_CHECK_CALL.finditer(reference))
    if not calls:
        return reference
    last = calls[-1]
    return (
        reference[: last.start()]
        + GUARD_SOURCE
        + f"\ncheck(_lm_eval_builtin_returns({last.group(1)}))\n"
        + reference[last.end() :]
    )
