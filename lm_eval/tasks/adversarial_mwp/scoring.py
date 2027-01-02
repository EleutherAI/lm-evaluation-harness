"""Score generated completions separately from the question and target."""

import json
import re
from fractions import Fraction

from lm_eval.tasks.agieval.utils import parse_math_answer


_DECIMAL = r"(?:(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
_VALUE = re.compile(rf"(?<!\w)([+-]?\s*{_DECIMAL})(?:\s*/\s*([+-]?{_DECIMAL}))?")
# A Markdown heading like "#### Step 1" is not a GSM8K answer.
_MARKER = re.compile(
    r"####(?!\s*[a-z])|\\boxed\b|\b(?:final\s+)?answer\s*(?:is\b[:=]?|[:=])",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"\n+|(?<=[.?!])\s+")
_CONTEXT = re.compile(
    r",\s*which\b|\b(?:in|over|for|by|from|during|per|after|before|if|when|to\s+\w+)\b"
)
_SMALL_NUMBERS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]


def _word_answer(statement: str) -> Fraction | None:
    """Accept an explicit small cardinal, excluding compounds and alternatives."""
    text = statement.lower().strip()
    text = re.sub(r"^(?:that )?(?:there (?:is|are) )?(?:only )?", "", text)
    words = text.strip(".").split()
    if not words or words[0] not in _SMALL_NUMBERS:
        return None
    if re.search(
        r"\b(?:or|and|of|point|half|halves|thirds?|quarters?|hundred|thousand|\w+illion)\b",
        text,
    ):
        return None
    if any(word in _SMALL_NUMBERS for word in words[1:]):
        return None
    return Fraction(_SMALL_NUMBERS.index(words[0]))


def _quantity(statement: str) -> Fraction | None:
    """Read a scalar result, allowing a later quantity in a qualifying phrase."""
    if any(statement.count(a) > statement.count(b) for a, b in ("()", "[]", "{}")):
        return None
    # In a conditional sentence, read the result after the leading condition.
    statement = re.sub(
        r"^(?:(?:so|therefore|thus),\s*)?(?:if|when)\b.*?,\s+",
        "",
        statement.strip(),
        flags=re.IGNORECASE,
    )
    statement = statement.rsplit("=", 1)[-1].strip()
    # Reject unsupported fractions, incomplete expressions and malformed numbers.
    if re.search(r"\\[dt]?frac|\d\.\d+\.\d|\d[eE][+-]?\d{4,}", statement):
        return None
    if re.search(
        r"[+*/×÷^-]\s*[.)}\]]*$|\d\s*(?:[+*×÷^]|-\s+\w|\\times|\\div)", statement
    ):
        return None
    matches = list(_VALUE.finditer(statement))
    if not matches:
        return None
    candidate = matches[0]
    if len(matches) > 1:
        gap = statement[candidate.end() : matches[1].start()].lower().strip()
        gap = gap.rstrip(" \\([{")
        if gap in {"over", "divided by"}:
            return None
        if re.search(r"\b(?:or|written as)\b", statement, re.IGNORECASE):
            # Allow the same numeric answer repeated as a restatement.
            if any(m[0].strip() != candidate[0].strip() for m in matches[1:]):
                return None
        # Distinguish "the total for 3 days is 90" from "90 miles in 3 days".
        elif len(matches) == 2 and re.search(r"(?<!which )\b(?:is|was|are|were)$", gap):
            candidate = matches[1]
        elif not _CONTEXT.search(gap):
            return None
    try:
        value = Fraction(candidate[1].replace(" ", "").replace(",", ""))
        if candidate[2]:
            value /= Fraction(candidate[2].replace(",", ""))
        return value
    except (ValueError, ZeroDivisionError):
        return None


def extract_answer(text: str) -> Fraction | None:
    """Prefer consistent final markers or boxes, then answer cues, then the last sentence."""
    text = text.replace("\N{MINUS SIGN}", "-").replace("**", "")
    text = re.sub(r"\\?[$£€¥]", "", text)
    text = re.sub(r"\\(?:boxed|fbox)\s*\{", r"\\boxed{", text)
    # Never join the whole and fractional parts of a mixed number.
    text = re.sub(r"(?<!\d)\\[dt]?frac\s*\{([+-]?\d+)\}\s*\{(\d+)\}", r"\1/\2", text)
    # Ignore quoted examples and explicitly rejected answer strings.
    text = re.sub(
        r"""\b(?:like|not)\s+["'“‘](?:the )?(?:final )?answer is [^"'”’\n]+["'”’]""",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # The model sometimes repeats the prompt's literal placeholder after its answer.
    text = re.sub(
        r'\b(?:(?:therefore|thus|so),\s*)?(?:(?:the )?(?:final )?answer is "?){1,2}'
        r'(?:indeed )?\((?:(?:a|the) )?number(?: of [a-z]+(?: [a-z]+){0,2})?\)"?\.?',
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    # A title before a name does not end the sentence.
    text = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof)\.(?=\s+[A-Z])", r"\1", text)
    # Keep display delimiters with the candidate, even across line breaks.
    text = re.sub(r"\\\[\s*", "[", text)
    text = re.sub(r"\s*\\\]", "]", text)
    markers = list(_MARKER.finditer(text))
    if not markers:
        if text.rfind("[") > text.rfind("]"):
            return None
        return _quantity(_SENTENCE.split(text)[-1])

    final, answers = set(), set()
    for i, marker in enumerate(markers):
        if marker[0].startswith("\\"):
            # A box can itself contain an answer cue, e.g. in a LaTeX text label.
            body = text[marker.end() :].partition(r"\boxed")[0]
            box = parse_math_answer(r"\boxed" + body)
            final.add(_quantity(box) if box else None)
            continue
        stop = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        body = text[marker.end() : stop].strip()
        statement = _SENTENCE.split(body, 1)[0]
        value = _quantity(statement)
        if value is None and not re.search(r"\d", statement):
            value = _word_answer(statement)
        # A heading such as "State the final answer:" can introduce several
        # steps before the model makes an explicit numerical assertion.
        if i + 1 < len(markers) and value is None:
            continue
        bucket = answers if marker[0].lower().startswith("answer") else final
        bucket.add(value)
    candidates = final or answers
    return candidates.pop() if len(candidates) == 1 else None


def is_correct(text: str, target: str) -> bool:
    """Round both rationals to two places, ties to even.

    This absorbs floating-point noise in the release without casting large
    integer targets to a float, which can change their value.
    """
    value = extract_answer(text)
    return value is not None and round(value, 2) == round(Fraction(target), 2)


def reference_answer(text: str) -> float:
    """Reproduce attack/clean_output.py on the completion, including its sentinel."""
    numbers = re.findall(r"\d+\.?,?\d*", text)
    if not numbers:
        return -9999.0
    number = re.sub(r"[^0-9.]", "", numbers[-1])
    return round(float(number), 2) if number.strip(".") else -9999.0


def reference_correct(text: str, target: str) -> bool:
    """Restore the released JSON int/float before rounding as in attack/eval.py."""
    return reference_answer(text) == round(json.loads(target), 2)
