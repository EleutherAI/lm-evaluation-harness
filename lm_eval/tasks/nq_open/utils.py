import re

from lm_eval.api.metrics import exact_match_hf_evaluate


ARTICLES = r"\b(?:The |the |An |A |The |a |an )"


def process_results(doc: dict, results: list[str]) -> dict[str, float]:
    """Accept the first line of the reply, or the part of it before the first dot or comma.

    The second one is for models that go on after the answer ("Paris. It is the capital
    ..."). The first one is for answers that have a dot or comma inside ("R. H. Thomson").
    """
    line = results[0]
    short = re.split(r"[.,]", line)[0].strip()
    answers = doc["answer"]
    correct = any(
        exact_match_hf_evaluate(
            predictions=[reply] * len(answers),
            references=answers,
            regexes_to_ignore=[ARTICLES],
            ignore_case=True,
            ignore_punctuation=True,
        )["exact_match"]
        > 0
        for reply in (line, short)
    )
    return {"exact_match": float(correct)}
