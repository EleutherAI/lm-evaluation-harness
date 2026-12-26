import random
import re
import string
from typing import Any

import datasets
import numpy as np


# Upstream string, copied verbatim from
# https://github.com/Future-House/LAB-Bench/blob/main/labbench/utils.py
# (`REFUSE_CHOICE`). Note there is no trailing period.
REFUSE_CHOICE = "Insufficient information to answer the question"

ALPHABET = string.ascii_uppercase

# Upstream shuffles the options with an unseeded `random.shuffle`, so option
# order differs from run to run. We shuffle with a seed derived from the
# question id instead, which keeps the harness reproducible and makes the
# option order independent of `--limit` and of the dataset row order.
SHUFFLE_SEED = 42

# Upstream's `MCQ_INSTRUCT_TEMPLATE`, from
# https://github.com/Future-House/LAB-Bench/blob/main/labbench/zero_shot.py
# The `Think step by step.` line is upstream's `{cot}` slot, filled from
# `chembench.constant.COT_PROMPT`; `BaseZeroShotAgent` has `use_cot=True` by
# default, so this is upstream's default prompt.
COT_HEADER = (
    "The following is a multiple choice question about biology.\n"
    "Please answer by responding with the letter of the correct answer.\n"
    "Think step by step."
)
COT_FOOTER = (
    "You MUST include the letter of the correct answer within the following"
    " tags: [ANSWER] and [/ANSWER].\nFor example, '[ANSWER]<answer>[/ANSWER]',"
    " where <answer> is the correct letter.\nAlways answer in exactly this"
    " format of a single letter between the two tags, even if you are unsure."
    "\nWe require this because we use automatic parsing."
)

# The header of the same template, without the parts that only make sense when
# the model generates text. Used by the `_mc` variant.
MC_HEADER = (
    "The following is a multiple choice question about biology.\n"
    "Please answer by responding with the letter of the correct answer."
)

# `chembench.constant.MCQ_REGEX_TEMPLATE_1`, the pattern upstream parses
# answers with (via `chembench.prompter.prepare_mcq_answer`).
MCQ_TAG_PATTERN = re.compile(
    r"(?:\[ANSWER\]|\[ANS\]|<ANS>|<ANSWER>|<ans>)\s*([A-Z](?:,\s*[A-Z])*)\s*"
    r"(?:\..*?|,.*?)?(?:\[/?ANSWER\]|\[/ANS\]|</ANS>|</ANSWER>|</ans>)",
    re.DOTALL,
)


def _shuffled_options(doc: dict[str, Any]) -> tuple[list[str], int, int]:
    """Return (options, gold index, refusal index) for one question.

    The pre-shuffle option list is built in the same order as upstream's
    `randomize_choices`: [ideal, REFUSE_CHOICE, *distractors].
    """
    options = [doc["ideal"], REFUSE_CHOICE, *doc["distractors"]]
    if len(options) > len(ALPHABET):
        raise ValueError(f"Too many options for question {doc['id']}")

    perm = list(range(len(options)))
    random.Random(f"{SHUFFLE_SEED}:{doc['id']}").shuffle(perm)

    return [options[i] for i in perm], perm.index(0), perm.index(1)


def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process(doc: dict[str, Any]) -> dict[str, Any]:
        options, gold, refusal = _shuffled_options(doc)
        question = doc["question"]
        # ProtocolQA is the only text subset carrying a protocol body.
        if doc.get("protocol"):
            question = f"Protocol: {doc['protocol']}\n\n{question}"
        rendered = "\n".join(
            f"({letter}) {option}"
            for letter, option in zip(ALPHABET, options, strict=False)
        )
        body = f"Question: {question}\n\nOptions:\n{rendered}"
        return {
            "query_cot": f"{COT_HEADER}\n\n{body}\n\n{COT_FOOTER}",
            "query_mc": f"{MC_HEADER}\n\n{body}\n\nAnswer:",
            "options": options,
            "gold": gold,
            "refusal_index": refusal,
        }

    return dataset.map(_process)


def doc_to_choice(doc: dict[str, Any]) -> list[str]:
    return list(ALPHABET[: len(doc["options"])])


def doc_to_target_letter(doc: dict[str, Any]) -> str:
    return ALPHABET[doc["gold"]]


def _scores(pred: int | None, doc: dict[str, Any]) -> dict:
    """Upstream's three metrics for one question.

    `sure` is upstream's flag for "the model did not pick the refusal option";
    an answer that could not be parsed is counted as sure but incorrect, as
    upstream does (`agent_output` is None, which equals neither the target nor
    the refusal letter). See
    https://github.com/Future-House/LAB-Bench/blob/main/labbench/evaluator.py
    """
    correct = float(pred == doc["gold"])
    sure = float(pred != doc["refusal_index"])
    return {
        "acc": correct,
        "precision": (correct, sure),
        "coverage": sure,
    }


def process_results(doc: dict[str, Any], results: list[tuple[float, bool]]) -> dict:
    lls = [loglikelihood for loglikelihood, _ in results]
    return _scores(int(np.argmax(lls)), doc)


def extract_answer(completion: str, n_options: int) -> int | None:
    """Index of the option the model answered with, or None if unparseable.

    Mirrors upstream's two-step parse: find the tagged answer with
    `chembench`'s `MCQ_REGEX_TEMPLATE_1`, then keep the first letter that is a
    valid option. `chembench` also has untagged fallbacks; of those only the
    "the whole completion is a single letter" case is reproduced here.
    """
    # A list, not a string slice: `"" in "ABCDE"` and `"AB" in "ABCDE"` are
    # both true for a string, which would misparse empty or multi-letter text.
    allowed = list(ALPHABET[:n_options])

    tagged = MCQ_TAG_PATTERN.findall(completion)
    if tagged:
        for candidate in tagged[0].split(","):
            letter = candidate.strip().upper()
            if letter in allowed:
                return allowed.index(letter)

    stripped = completion.strip().upper()
    if stripped in allowed:
        return allowed.index(stripped)

    return None


def process_results_cot(doc: dict[str, Any], results: list[str]) -> dict:
    pred = extract_answer(results[0], len(doc["options"]))
    scores = _scores(pred, doc)
    # Not an upstream metric: a diagnostic for how often the model failed to
    # answer in the required format. Unparseable answers are already counted as
    # incorrect, so a high value here means the score is measuring instruction
    # following rather than biology.
    scores["parse_failure"] = float(pred is None)
    return scores


def agg_precision(items: list[tuple[float, float]]) -> float:
    """Upstream precision: correct answers divided by non-refused answers."""
    n_sure = sum(sure for _, sure in items)
    if not n_sure:
        return 0.0
    return sum(correct for correct, _ in items) / n_sure
