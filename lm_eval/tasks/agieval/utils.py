# Answer parsing and normalization code, from
# https://github.com/ruixiangcui/AGIEval/blob/main/src/
# math_equivalence.py and post_process.py
import re

import numpy as np


_ANSWER_CUE = re.compile(r"\banswer(?:\s+is\b|\s*:)|答案\s*[是为:：]", re.IGNORECASE)
_PROSE_WORD = re.compile(r"(?:^|\s)[^\W\d_]{2,}")


def _last_boxed_answer(text: str) -> str | None:
    start = text.rfind(r"\boxed")
    if start < 0 or not text.startswith(r"\boxed{", start):
        return None

    start += len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


def _answer_text(response: str) -> str:
    # Both prompts end in an answer cue. A direct answer takes precedence over
    # numbers, math and repeated cues in a subsequent explanation.
    lines = response.strip().lstrip(":：").strip().splitlines()
    if not lines:
        return ""
    first = lines[0]
    if len(lines) == 1 or ";" in first:
        return first

    # A chain of calculations or introductory prose can precede a separate
    # answer. A single equation can itself be the answer.
    if first.count("=") > 1 or _PROSE_WORD.match(first):
        for i, line in enumerate(lines):
            if _ANSWER_CUE.search(line) or r"\boxed{" in line:
                lines = lines[i:]
                break

    # The cue or opening brace may sit on a line of its own.
    if (cue := _ANSWER_CUE.search(lines[0])) and not lines[0][cue.end() :].strip():
        lines = [line for line in lines[1:] if line.strip()]
        if not lines:
            return ""
    if r"\boxed{" in lines[0] and _last_boxed_answer(lines[0]) is None:
        return "\n".join(lines)
    return lines[0]


def parse_math_answer(raw_string: str) -> str | None:
    """Extract a final answer from free-form model output."""
    if r"\boxed" in raw_string:
        return _last_boxed_answer(raw_string)

    # The two task prompts end in "The answer is" and "答案：" respectively.
    # Models sometimes repeat this cue before an unboxed expression.
    answer = _ANSWER_CUE.split(raw_string)[-1].strip()

    # MathCloze may have several blanks, only some of which use dollar signs.
    if ";" in answer:
        return answer
    matches = re.findall(r"\$(.*)\$", answer)
    if matches:
        return matches[-1]

    # Restrict the numeric fallback to prose such as "We get 42 meters".
    # A LaTeX command or a single variable does not count as a word.
    has_words = _PROSE_WORD.search(answer)
    lhs, sep, rhs = answer.rpartition("=")
    # A calculation like 2 + 4 = 6 ends in a result. An equation like
    # 2x + y = 6 can itself be the answer.
    if sep and (has_words or not any(c.isalpha() for c in lhs)):
        return rhs.split(r"\n")[0].strip()
    if not has_words:
        return answer

    # If the last number belongs to a fraction, don't fall back to its
    # denominator or to an earlier number in the explanation.
    match = re.search(
        r"(?:^|[\s:：])(\$?-?\d+(?:\.\d+)?)(?=[.,!?。]?(?:\s|$))\D*$", answer
    )
    return match.group(1) if match else answer


# code from https://github.com/hendrycks/math/blob/main/modeling/math_equivalence.py
def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        if string != f"{a}/{b}":
            return string
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except ValueError:
        return string


def _remove_right_units(string):
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def _strip_string(string):
    # linebreaks
    string = string.replace("\n", "")
    # print(string)

    # remove inverse spaces
    string = string.replace("\\!", "")
    # print(string)

    # replace \\ with \
    string = string.replace("\\\\", "\\")
    # print(string)

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    # print(string)

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    # print(string)

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # The Gaokao reference can wrap each blank in its own pair of dollar signs.
    string = string.replace("\\$", "").replace("$", "")

    # remove units (on the right)
    string = _remove_right_units(string)

    # remove percentage
    string = string.replace("\\%", "")
    string = string.replace(r"\%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # Drop a single-variable assignment like x = 3, but preserve 2x = 3.
    lhs, sep, rhs = string.partition("=")
    if sep and re.fullmatch(r"[a-zA-Z]", lhs.strip()) and "=" not in rhs:
        string = rhs

    # fix sqrt3 --> sqrt{3}
    string = _fix_sqrt(string)

    # remove spaces
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    string = _fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = _fix_a_slash_b(string)

    return string


def _normalize_answer(answer: str | None) -> str:
    if not answer:
        return ""
    answer = answer.strip().removesuffix(".").removesuffix("。")
    if (answer.startswith(r"\(") and answer.endswith(r"\)")) or (
        answer.startswith("**") and answer.endswith("**")
    ):
        answer = answer[2:-2].strip()
    try:
        return _strip_string(answer)
    except (AssertionError, IndexError):
        # Malformed LaTeX may not have all the expected units or operands.
        return answer


def is_equiv(str1, str2, verbose=False):
    if not str1 or not str2:
        return False
    # A dataset reference is already the final answer. Applying the model
    # output extractor here can reduce a fraction to just its denominator.
    reference = _normalize_answer(
        _last_boxed_answer(str2) if r"\boxed" in str2 else str2
    )
    if not reference:
        return False

    # Select the answer before normalization removes line breaks.
    str1 = _answer_text(str1)
    # Accept a complete answer before interpreting the response as prose.
    prediction = _normalize_answer(str1)
    if prediction != reference:
        prediction = _normalize_answer(parse_math_answer(str1))
    if verbose:
        print(prediction, reference)
    return prediction == reference


def process_results(doc: dict, results: list[str]) -> dict[str, int]:
    return {"acc": int(is_equiv(results[0], doc["answer"]))}


# use a custom process_results() function, because AGIEval can have multiple valid answers
def process_results_mcqa(doc, results):
    results = [result[0] for result in results]

    gold = doc["gold"]

    acc = 1.0 if int(np.argmax(results)) in gold else 0.0
    completion_len = np.array([float(len(i)) for i in doc["choices"]])
    acc_norm = 1.0 if int(np.argmax(results / completion_len)) in gold else 0.0

    return {
        "acc": acc,
        "acc_norm": acc_norm,
    }
