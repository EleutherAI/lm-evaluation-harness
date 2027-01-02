import json
import logging
import os
import re
import unicodedata
from functools import cache
from itertools import permutations


eval_logger = logging.getLogger(__name__)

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

MAX_RANK = 10
MAX_ANSWER_WORDS = 20
MAX_ANSWER_CHARS = 500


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


_GREEK = str.maketrans(
    {"α": " alpha ", "β": " beta ", "γ": " gamma ", "δ": " delta ", "æ": "ae"}
)
_ROMAN = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
    "vi": "6",
    "vii": "7",
    "viii": "8",
    "ix": "9",
    "x": "10",
    "xi": "11",
    "xii": "12",
    "xiii": "13",
    "xiv": "14",
    "xv": "15",
    "xvi": "16",
    "xvii": "17",
    "xviii": "18",
    "xix": "19",
    "xx": "20",
}
_ROMAN_PATTERN = "|".join(sorted(_ROMAN, key=len, reverse=True))


def _normalize(text):
    """Reduce the common spellings of one name to a single form."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.translate(_GREEK)
    text = re.sub(r"['’]s?\b", "", text)
    text = " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())
    # "type Ia" and "type 1a"; without "type", "IVa" could be an abbreviation.
    text = re.sub(
        rf"\b(?:type ({_ROMAN_PATTERN})([a-z]{{0,2}})|disease ({_ROMAN_PATTERN})([a-e]))\b",
        lambda match: (
            f"type {_ROMAN[match[1]]}{match[2]}"
            if match[1]
            else f"disease {_ROMAN[match[3]]}{match[4]}"
        ),
        text,
    )
    # "Carbamoyl phosphate synthetase I deficiency", but not "X-linked" or "group I".
    text = re.sub(
        rf"(?<!\bgroup )\b({_ROMAN_PATTERN})\b(?! linked| chromosom)",
        lambda match: _ROMAN[match[1]],
        text,
    )
    text = re.sub(r"\btype (?=\d)", "", text)
    text = re.sub(r"\b(disorder|disease|syndrome)s\b", r"\1", text)
    # British spelling.
    return text.replace("ae", "e").replace("oe", "e")


# Parts of an OMIM title that do not change which disease is meant.
_QUALIFIER = re.compile(
    r"^(?:\d+[a-z]*|susceptibility to|somatic|mosaic|digenic)$", re.IGNORECASE
)
# Fragments left by splitting a name on "/" that are not a disease on their own.
# "PCD" for primary carnitine deficiency nearly always means primary ciliary dyskinesia,
# and "IVA" for isovaleric acidemia is also a subtype number.
_GENERIC = {"familial", "cardiomyopathy", "beta", "nail type", "pcd", "iva"}
# The subtype in "Parkinson disease 7" or "Niemann-Pick disease type B".
_SUBTYPE = re.compile(r"\s(?:\d+[a-z]*|type [a-z]\d?)$")
# Words that turn the name after them into another diagnosis, e.g. "eosinophilic
# granulomatosis with polyangiitis", or that rule it out.
_OTHER_DISEASE = ("eosinophilic", "marinesco", "maternal", "non", "not", "unlike")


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
    # "MCADD" is also written "MCAD deficiency".
    if any(alias.endswith(" deficiency") for alias in aliases):
        aliases |= {
            f"{alias[:-1]} deficiency"
            for alias in aliases
            if re.fullmatch(r"[a-z]{2,5}d", alias) and alias not in _GENERIC
        }
    # A single word is not enough: "Thrombocytopenia 3" would accept a mere symptom.
    without_subtype = {_SUBTYPE.sub("", alias) for alias in aliases}
    # Two endings used for the same disease. Only on the full name: "glutaric aciduria"
    # without its number is also a symptom that the prompt can list.
    aliases |= {alias.replace("aciduria", "acidemia") for alias in aliases} | {
        alias.replace("acidemia", "aciduria") for alias in aliases
    }
    aliases |= {alias for alias in without_subtype if " " in alias}
    aliases |= _numbered_starts(disease_names)
    # "Cockayne syndrome B" for "Cockayne syndrome, type B".
    aliases |= {re.sub(r" type (?=[a-z]\d?$)", " ", alias) for alias in aliases}
    return {alias for alias in aliases if len(alias) >= 3 and alias not in _GENERIC}


def _numbered_starts(disease_names):
    """The start of titles such as "Spastic paraplegia 4, autosomal dominant"."""
    parts = [part for name in disease_names for part in re.split(r"[/;]", name)]
    starts = {_normalize(part.split(", ")[0]) for part in parts if ", " in part}
    return {start for start in starts if _SUBTYPE.search(start)}


# "Here are the top 10 diagnoses:"
_INTRODUCTION = r"(?:diagnos|condition|cause|likely|possib|\blist|following|\btop\b|here (?:are|is)).*:\W*$"
_NUMBER = r"\W*(?:(?:rank|diagnosis)\s*)?\d+\s*(?:[.):]|[-–—]\s)"


def _ranked_answers(response):
    """Up to ten diagnoses, in the order the model gave them.

    These are the numbered lines, or the non-empty lines if none are numbered. A list
    written on a single line is split at its numbers, semicolons or commas.
    """
    lines = [
        line
        for line in response.splitlines()
        if line.strip() and not line.strip().startswith("```")
    ]
    if len(lines) == 1:
        lines = re.split(r"\s(?=\d{1,2}[.)]\s)", lines[0])
    numbered = [line for line in lines if re.match(_NUMBER, line, re.IGNORECASE)]
    if numbered:
        # Indented lines that count from 1 again are points under a diagnosis.
        limit = len(numbered[0]) - len(numbered[0].lstrip()) + 1
        indented = [x for x in numbered if len(x) - len(x.lstrip()) > limit]
        if any(re.match(r"\W*1\b", line) for line in indented):
            numbered = [line for line in numbered if line not in indented]
        lines = numbered
    elif len(lines) > 1 and re.search(_INTRODUCTION, lines[0], re.IGNORECASE):
        lines = lines[1:]
    answers = []
    for line in lines:
        line = re.sub(rf"^{_NUMBER}", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^\W*diagnosis\W*:", "", line, flags=re.IGNORECASE)
        line = re.sub(r"^[\s*]*(?=\*\*)|^\*\*\s+", "", line).strip()
        # Keep the diagnosis and drop the explanation, which can name other diseases:
        # "**Disease**: explanation" or "Disease - explanation".
        bold = re.match(r"\*\*(.+?)\*\*", line)
        answers.append(bold.group(1) if bold else re.split(r":|—| [-–] ", line)[0])
    if len(answers) == 1:
        # "Tyrosinemia, type I" and "Citrullinemia, type II, adult-onset" are one name.
        parts = re.split(r";\s*|,(?!\d)\s*", answers[0])
        one_name = len(parts) <= 4 and re.search(
            r", (?:type\b|\d+[a-z]?(?:,|$))", answers[0], re.IGNORECASE
        )
        answers = parts if len(parts) > 2 and not one_name else answers
    return [_shorten(answer) for answer in answers[:MAX_RANK]]


def _shorten(answer):
    """Keep the diagnosis of a long line: "Multiple system atrophy, particularly ..."."""
    # The comma in "Cockayne syndrome, type A" is part of the name.
    for text in (answer, re.split(r"[,;](?!\s*(?:type\b|\d))", answer)[0]):
        if len(text) <= MAX_ANSWER_CHARS and len(text.split()) <= MAX_ANSWER_WORDS:
            return text
    # Text that is still long is a sentence or a list of symptoms, not a diagnosis.
    return ""


def _spellings(answer):
    """The answer as written, without its brackets, and the text in each bracket.

    Brackets can split a name, "ornithine transcarbamylase (OTC) deficiency", or hold
    a likelihood, "phenylketonuria (60%)". A subtype, "(type 2)", is part of the name.
    """
    # The article in "Niemann-Pick disease, a lipid storage disorder" is not a subtype.
    answer = re.sub(r", an? ", ", ", answer)
    answer = re.sub(r"[(\[](type\b[^)\]]*)[)\]]", r"\1", answer, flags=re.IGNORECASE)
    brackets = r"[(\[]([^)\]]*)[)\]]"
    # "Glutaric acidemia (GA) type II" must keep its number next to the name.
    answer = re.sub(
        rf"\s*{brackets}(?=,? (?:type\b|\d|(?:{_ROMAN_PATTERN})\b))",
        "",
        answer,
        flags=re.IGNORECASE,
    )
    answer = re.sub(r"\d+(?:\.\d+)?\s*%", "", answer)
    outside = re.sub(brackets, " ", answer)
    return [_normalize(x) for x in (answer, outside, *re.findall(brackets, answer))]


def _find_rank(response, disease_names):
    """Rank of the first answer that names the reference disease, or None."""
    aliases = _aliases(disease_names)
    names = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    if not names:
        return None
    # "spastic paraplegia" must not match the answer "spastic paraplegia type 4":
    # a number the reference does not have means a different subtype. So does a letter,
    # if the reference has one: "multiple system atrophy" still accepts "MSA-C".
    other = r" \d"
    if any(re.search(r" type [a-z]\d?$", alias) for alias in aliases):
        other += r"| (?:type )?[a-z]\d?\b"
    not_after = "".join(rf"(?<!\b{word} )" for word in _OTHER_DISEASE)
    pattern = re.compile(rf"{not_after}\b(?:{names})\b(?!{other})")
    # "Spastic ataxia" is accepted for "Spastic ataxia 8, autosomal recessive", but only
    # as the whole answer: "spastic ataxia of Charlevoix-Saguenay" is another disease.
    unnumbered = {_SUBTYPE.sub("", name) for name in _numbered_starts(disease_names)}
    unnumbered = {name for name in unnumbered if " " in name}
    for rank, answer in enumerate(_ranked_answers(response), start=1):
        if any(x in unnumbered or pattern.search(x) for x in _spellings(answer)):
            return rank
    return None


def _recall_at_k(rank):
    return {f"recall_at_{k}": float(rank is not None and rank <= k) for k in (1, 3, 10)}


def process_results(doc, results):
    return _recall_at_k(_find_rank(results[0] or "", doc["disease_names"]))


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
    # There is no default: OpenAI shut down the reference's gpt-3.5-turbo-1106.
    model = os.getenv("RAREBENCH_JUDGE_MODEL")
    if not model:
        raise ValueError(
            "Set RAREBENCH_JUDGE_MODEL to the model that judges the "
            "rarebench *_llm_judged tasks."
        )
    response = _judge_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(
                    prediction=prediction, reference=reference
                ),
            },
        ],
        seed=42,
    )
    return response.choices[0].message.content or ""


def process_results_llm_judged(doc, results):
    """Recall as in the reference: an LLM judge returns the rank or "No"."""
    prediction = (results[0] or "").replace("\n\n\n", "")
    if not prediction.strip():
        return _recall_at_k(None)
    reply = _judge(prediction, doc_to_target(doc))
    reply = reply.split("</think>")[-1]
    # "3 (No other match)" is a rank, "None of the 10" is not.
    says_no = re.match(r"\D*(?:\b(?:no|not|none)\b|否)", reply, re.IGNORECASE)
    match = None if says_no else re.search(r"(?<![\d-])(?:10|[1-9])\b(?!-)", reply)
    if not says_no and not match:
        eval_logger.warning("The judge gave no rank, counted as a miss: %r", reply)
    return _recall_at_k(int(match.group()) if match else None)
