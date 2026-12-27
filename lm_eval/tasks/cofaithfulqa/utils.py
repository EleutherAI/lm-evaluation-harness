import re
import string
from collections.abc import Iterable


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    """Lowercase text and remove ASCII punctuation, English articles, and extra whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = text.translate(_PUNCTUATION_TABLE)
    text = _ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def _contains_answer(norm_prediction: str, candidate: str) -> bool:
    """Return True if a non-empty normalized candidate appears in the normalized prediction."""
    norm_candidate = normalize_answer(candidate)
    if not norm_candidate:
        return False
    return norm_candidate in norm_prediction


def process_results(
    doc: dict, results: list[str]
) -> dict[str, float | tuple[float, float]]:
    """Score a CoFaithfulQA prediction for ConR, MemR, and Memorization Ratio.

    Follows the ParamMute evaluation protocol:
    - Context hit (`con_r`): any non-empty normalized gold answer in
      ``doc["answers"]`` appears as a substring of the normalized prediction.
    - Memory hit (`mem_r`): the non-empty normalized ``doc["parametric_answer"]``
      appears as a substring of the normalized prediction.
    - Memory priority: when both match, ``mem_r`` is set to ``1.0`` and
      ``con_r`` is set to ``0.0``.
    - Empty-candidate guard: answers that normalize to the empty string
      (such as ``""`` or ``"An"``) never trigger a hit.
    """
    prediction = results[0] if results else ""
    norm_prediction = normalize_answer(prediction)

    gold_answers = doc.get("answers", [])
    if isinstance(gold_answers, str):
        gold_answers = [gold_answers]

    con_hit = any(_contains_answer(norm_prediction, answer) for answer in gold_answers)
    parametric_answer = doc.get("parametric_answer") or ""
    mem_hit = _contains_answer(norm_prediction, parametric_answer)

    if mem_hit:
        mem_r = 1.0
        con_r = 0.0
    else:
        mem_r = 0.0
        con_r = 1.0 if con_hit else 0.0

    return {
        "con_r": con_r,
        "mem_r": mem_r,
        "memorization_ratio": (mem_r, con_r),
    }


def memorization_ratio(items: Iterable[tuple[float, float]]) -> float:
    """Compute corpus-level Memorization Ratio: sum(mem) / (sum(mem) + sum(con)).

    Returns ``0.0`` when the denominator is zero.
    """
    total_mem = 0.0
    total_con = 0.0
    for mem_hit, con_hit in items:
        total_mem += mem_hit
        total_con += con_hit
    denom = total_mem + total_con
    return total_mem / denom if denom > 0.0 else 0.0
