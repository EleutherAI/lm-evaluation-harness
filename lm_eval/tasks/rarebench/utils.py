import json
import os
import re
import unicodedata
from functools import cache
from itertools import permutations


DATASET_ID = "chenxz/RareBench"
DATASET_REVISION = "6f054e04071953ef2c1779b279074245f2ab398c"

# Zero-shot diagnosis prompt from the reference implementation (prompt.py).
PROMPT = (
    "Patient's phenotype: {phenotype}\n"
    "Enumerate the top 10 most likely diagnoses. Be precise, listing one diagnosis "
    "per line, and try to cover many unique possibilities (at least 10). "
    "The top 10 diagnoses are:"
)

# Judge prompt from the reference implementation (utils/evaluation.py).
JUDGE_SYSTEM_PROMPT = "You are a specialist in the field of rare diseases."
JUDGE_PROMPT = (
    "I will now give you ten predicted diseases if the predicted diagnosis is in the "
    'standard diagnosis. Please output the predicted rank, otherwise output "No", only '
    'output "No" or "1-10" numbers, if the predicted disease has multiple conditions, '
    'only output the top rank. Output only "No" or one number, no additional output.'
    "Predicted diseases: {prediction}\n"
    "Standard diagnosis: {reference}\n"
)

# The reference judges with GPT-3.5 Turbo by default. Set RAREBENCH_JUDGE_MODEL to
# change it, and OPENAI_BASE_URL to use any OpenAI-compatible server.
JUDGE_MODEL = "gpt-3.5-turbo-1106"

MAX_RANK = 10
MAX_ANSWER_WORDS = 20


@cache
def _load_mapping(name):
    """Load a code-to-name mapping that ships with the dataset."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        filename=f"mapping/{name}.json",
        revision=DATASET_REVISION,
    )
    with open(path, encoding="utf-8-sig") as handle:
        return json.load(handle)


def process_docs(dataset):
    """Replace phenotype and disease codes with names, as in the reference.

    Codes without a name are skipped, as in the reference. Cases left without any
    disease name cannot be scored and are dropped (one case, in HMS).
    """
    phenotypes = _load_mapping("phenotype_mapping")
    diseases = _load_mapping("disease_mapping")

    def _map(doc):
        return {
            "phenotype_names": [
                phenotypes[code] for code in doc["Phenotype"] if code in phenotypes
            ],
            "disease_names": [
                diseases[code] for code in doc["RareDisease"] if code in diseases
            ],
        }

    return dataset.map(_map).filter(lambda doc: len(doc["disease_names"]) > 0)


def doc_to_text(doc):
    return PROMPT.format(phenotype=",".join(doc["phenotype_names"]))


def doc_to_target(doc):
    return ",".join(doc["disease_names"])


# --- Rule-based scoring -------------------------------------------------------


def _normalize(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"['’]s?\b", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


# Parts of an OMIM title that do not change which disease is meant.
_QUALIFIER = re.compile(
    r"^(?:\d+[a-z]*|susceptibility to|somatic|mosaic|digenic)$", re.IGNORECASE
)
# Fragments left by splitting a name on "/" that are not a disease on their own.
_GENERIC = {"familial", "cardiomyopathy", "beta", "nail type"}
# The number of a genetic subtype, e.g. "Parkinson disease 7".
_SUBTYPE = re.compile(r"\s(?:type )?\d+[a-z]*$")


def _aliases(disease_names):
    """Every English name and abbreviation accepted for a case.

    A mapped name joins alternatives with "/" and ";", e.g. "Phenylketonuria; PKU;
    /Phenylketonuria". OMIM titles are inverted, so "Cardiomyopathy, familial
    restrictive, 1" also accepts "familial restrictive cardiomyopathy". The number of a
    genetic subtype may be left out, since symptoms alone rarely settle it.
    """
    aliases = set()
    for name in disease_names:
        for part in re.split(r"[/;]", name):
            # Skip Chinese names: the task prompts and answers are in English.
            if re.search(r"[\u4e00-\u9fff]", part):
                continue
            aliases.add(_normalize(part))
            pieces = [p for p in part.split(", ") if not _QUALIFIER.match(p.strip())]
            if 1 < len(pieces) <= 4:
                for order in permutations(pieces[1:]):
                    aliases.add(_normalize(" ".join([*order, pieces[0]])))
            else:
                aliases.add(_normalize(", ".join(pieces)))
    # A single word is not enough: "Thrombocytopenia 3" would accept a mere symptom.
    without_subtype = {_SUBTYPE.sub("", alias) for alias in aliases}
    aliases |= {alias for alias in without_subtype if " " in alias}
    return {alias for alias in aliases if len(alias) >= 3 and alias not in _GENERIC}


def _ranked_answers(response):
    """Up to ten diagnoses, in the order the model gave them.

    These are the numbered lines, or the non-empty lines if none are numbered. A list
    written on a single line is split at its commas.
    """
    lines = [line for line in response.splitlines() if line.strip()]
    numbered = [line for line in lines if re.match(r"\W*\d+\s*[.):]", line)]
    answers = []
    for line in numbered or lines:
        line = re.sub(r"^\W*\d+\s*[.):]", "", line).strip()
        # Keep the diagnosis and drop the explanation, which can name other diseases:
        # "**Disease**: explanation" or "Disease - explanation".
        bold = re.match(r"\*\*(.+?)\*\*", line)
        answers.append(bold.group(1) if bold else re.split(r":| [-–—] ", line)[0])
    if len(answers) == 1:
        answers = answers[0].split(", ")
    # Longer text is a sentence or a list of symptoms, not a diagnosis.
    return [
        answer if len(answer.split()) <= MAX_ANSWER_WORDS else ""
        for answer in answers[:MAX_RANK]
    ]


def _find_rank(response, disease_names):
    """Rank of the first answer that names the reference disease, or None."""
    names = "|".join(
        re.escape(a) for a in sorted(_aliases(disease_names), key=len, reverse=True)
    )
    if not names:
        return None
    # "spastic paraplegia" must not match the answer "spastic paraplegia type 4":
    # a number the reference does not have means a different subtype.
    pattern = re.compile(rf"\b(?:{names})\b(?! (?:type )?\d)")
    for rank, answer in enumerate(_ranked_answers(response), start=1):
        if pattern.search(_normalize(answer)):
            return rank
    return None


def _recall_at_k(rank):
    return {f"recall_at_{k}": float(rank is not None and rank <= k) for k in (1, 3, 10)}


def process_results(doc, results):
    return _recall_at_k(_find_rank(results[0], doc["disease_names"]))


# --- LLM-judged scoring -------------------------------------------------------


@cache
def _judge_client():
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "The rarebench *_llm_judged tasks need the openai package: "
            "pip install openai"
        ) from exc
    return OpenAI(max_retries=5)


def _judge(prediction, reference):
    response = _judge_client().chat.completions.create(
        model=os.getenv("RAREBENCH_JUDGE_MODEL", JUDGE_MODEL),
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    prediction=prediction, reference=reference
                ),
            },
        ],
        temperature=0.0,
        max_tokens=8,
    )
    return response.choices[0].message.content or ""


def process_results_llm_judged(doc, results):
    """Recall as in the reference: an LLM judge returns the rank or "No"."""
    prediction = results[0].replace("\n\n\n", "")
    if not prediction.strip():
        return _recall_at_k(None)
    reply = _judge(prediction, doc_to_target(doc))
    match = None if "No" in reply else re.search(r"\b(?:10|[1-9])\b", reply)
    return _recall_at_k(int(match.group()) if match else None)
