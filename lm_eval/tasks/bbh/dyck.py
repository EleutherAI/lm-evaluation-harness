"""Flexible answer extraction for BBH Dyck Languages."""

import re

from lm_eval.api.filter import Filter


_SEQUENCE = re.compile(r'[\[\](){}<>](?:[ \t"]*[\[\](){}<>])*')
# Do not pair an opening bracket in the reasoning with the answer in a
# later sentence, e.g. "The stack is [. The answer is ]".
_BRACKETED_TEXT = re.compile(r"([\[({<])([^\[\](){}<>\n.,;:!?]+)([\])}>])")


def _strip_prose_padding(match: re.Match[str]) -> str:
    """Treat '( no answer )' like '(no answer)' without touching '( )'."""
    opening, body, closing = match.groups()
    if opening + closing in ("()", "[]", "{}", "<>") and re.search(r"\w", body):
        return opening + body.strip() + closing
    return match.group()


class DyckFilter(Filter):
    """Select the first (direct) or last (CoT) standalone bracket sequence."""

    def __init__(self, group_select: int):
        self.group_select = group_select

    def _extract(self, response: str) -> str:
        if not isinstance(response, str):
            return "[invalid]"

        response = _BRACKETED_TEXT.sub(_strip_prose_padding, response)
        candidates = []
        # Check boundaries only after consuming a whole run. Otherwise a
        # rejected "x] ]" could still match the second "]" on its own.
        for match in _SEQUENCE.finditer(response):
            start, end = match.span()
            if start and not (
                response[start - 1].isspace() or response[start - 1] in ":=\"'`*“‘"
            ):
                continue
            if end < len(response) and not (
                response[end].isspace() or response[end] in ".,;:!?\"'`*”’"
            ):
                continue
            candidates.append(match.group())
        return candidates[self.group_select] if candidates else "[invalid]"

    def apply(self, resps, docs):
        return [[self._extract(response) for response in group] for group in resps]
