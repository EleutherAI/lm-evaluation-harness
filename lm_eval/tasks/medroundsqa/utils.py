import json
import os
import re
import string
from collections import Counter


# Single-turn prompt from the reference implementation (run_single_turn.py).
PROMPT = (
    "You are a medical doctor. Review the clinical record and return only the\n"
    "single most likely diagnosis, without explanation.\n\n"
    "Clinical record:\n{record}"
)

# Diagnosis-correctness judge prompt from the reference implementation
# (medroundsqa/prompts.py, paper Appendix J.1).
JUDGE_PROMPT = """
You are an expert medical evaluation judge.

Determine whether the model's proposed diagnosis is clinically equivalent to the
ground-truth diagnosis for this case.

Clinical record (reference diagnosis removed):
{question}

Model answer:
{model_answer}

Ground-truth diagnosis:
{ground_truth}

Mark correct for clear synonyms, standard abbreviations, or equivalent specificity
when the core diagnosis is the same. Mark incorrect for a different condition, a
symptom alone, an answer too vague to identify the diagnosis, a negated/rule-out
diagnosis, or an uncommitted differential. If multiple diagnoses are given, mark
correct only when the ground truth is clearly selected as primary.

Respond with exactly: correct or incorrect
""".strip()

DATASET_ID = "youssefkhalil320/MedRoundsQA"
DATASET_REVISION = "2b9b65e7a027cfb5ba67da4787dd6d0f38ffaac8"
DATA_FILE = "data/medroundsqa_merged_1387_gpt-4o.json"

# The paper judges with GPT-4o. Set MEDROUNDSQA_JUDGE_MODEL to change it, and
# OPENAI_BASE_URL to use any OpenAI-compatible server.
JUDGE_MODEL = os.getenv("MEDROUNDSQA_JUDGE_MODEL", "gpt-4o-2024-08-06")

_client = None


def load_dataset(**kwargs):
    """Read the released JSON as is.

    ``datasets`` would infer a JSON feature for the mixed-type record fields and
    decode strings such as ``"55"`` to numbers, changing the prompt text.
    """
    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        filename=DATA_FILE,
        revision=kwargs.get("revision", DATASET_REVISION),
    )
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    docs = []
    for row in rows:
        record = dict(row["record"])
        answer = record.pop("ground_truth_diagnosis")
        docs.append(
            {
                "id": str(row["id"]),
                "specialty": row["specialty"],
                "record_json": json.dumps(record, ensure_ascii=False),
                "answer": answer,
            }
        )
    return {"test": Dataset.from_list(docs)}


def doc_to_text(doc):
    return PROMPT.format(record=doc["record_json"])


def _normalize(text):
    text = text.lower()
    text = re.sub(
        r"^\s*(?:provisional |final |most likely )?diagnosis\s*:\s*", "", text
    )
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(?:a|an|the)\b", " ", text)
    return " ".join(text.split())


def _gold_variants(answer):
    """The reference, plus its two halves when it ends in a parenthetical alias.

    "hepatocellular carcinoma (HCC)" also accepts "hepatocellular carcinoma"
    and "HCC".
    """
    variants = {answer}
    match = re.match(r"^(.+?)\s*\(([^()]+)\)\s*$", answer)
    if match:
        variants.update(match.groups())
    return {v for v in map(_normalize, variants) if v}


def _first_line(text):
    return next((line for line in text.splitlines() if line.strip()), "")


def _f1(prediction, gold):
    pred_tokens, gold_tokens = prediction.split(), gold.split()
    common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred_tokens), common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def process_results(doc, results):
    """Judge-free string match on the first line of the answer."""
    prediction = _normalize(_first_line(results[0]))
    golds = _gold_variants(doc["answer"])
    return {
        "exact_match": float(prediction in golds),
        "f1": max(_f1(prediction, gold) for gold in golds),
    }


def _judge(prompt):
    global _client
    if _client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "medroundsqa_llm_judged needs the openai package: pip install openai"
            ) from exc
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("medroundsqa_llm_judged needs OPENAI_API_KEY to be set.")
        _client = OpenAI(max_retries=5)
    response = _client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=8,
    )
    return response.choices[0].message.content or ""


def process_results_llm_judged(doc, results):
    """Diagnostic accuracy as in the paper: an LLM judge decides equivalence.

    As in the reference evaluate_diagnoses.py, an empty answer or a judge reply
    without a verdict counts as incorrect.
    """
    answer = results[0].strip()
    if not answer:
        return {"acc": 0.0}
    reply = _judge(
        JUDGE_PROMPT.format(
            question=doc["record_json"],
            model_answer=answer,
            ground_truth=doc["answer"],
        )
    )
    match = re.search(r"\b(correct|incorrect)\b", reply.strip().lower())
    return {"acc": float(match is not None and match.group(1) == "correct")}
