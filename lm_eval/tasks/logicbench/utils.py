import json
import re
from pathlib import Path

from datasets import Dataset
from huggingface_hub import snapshot_download


ANSWER_LINE = re.compile(
    r"^[ \t]*Answer:[ \t]*(yes|no|choice_\d+)[ \t]*\.?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def _context(rule, sample):
    return {
        "logic_type": rule["type"],
        "axiom": rule["axiom"],
        "id": sample["id"],
        "context": sample["context"],
    }


def _bqa_rows(rule):
    for sample in rule["samples"]:
        context = _context(rule, sample)
        for pair in sample["qa_pairs"]:
            yield context | pair | {"labels": ["yes", "no"]}


def _mcqa_rows(rule):
    for sample in rule["samples"]:
        labels, texts = zip(*sample["choices"].items(), strict=True)
        yield _context(rule, sample) | {
            "question": sample["question"],
            "answer": sample["answer"],
            "labels": labels,
            "options": texts,
        }


def load_logicbench(revision, subset, **_):
    filename, rows_from_rule = {
        "BQA": ("data_instances.json", _bqa_rows),
        "MCQA": ("MCQ_data_instances.json", _mcqa_rows),
    }[subset]
    pattern = f"data/LogicBench(Eval)/{subset}/*/*/{filename}"
    root = Path(
        snapshot_download(
            "cogint/LogicBench-v1.0",
            repo_type="dataset",
            revision=revision,
            allow_patterns=pattern,
        )
    )
    files = sorted(root.glob(pattern))
    if len(files) != 25:
        raise FileNotFoundError(
            f"Expected 25 LogicBench {subset} files, found {len(files)}"
        )

    # Flatten the JSON before Arrow infers a schema for the variable answer options.
    rows = [
        row for path in files for row in rows_from_rule(json.loads(path.read_bytes()))
    ]
    return {"test": Dataset.from_list(rows)}


def doc_to_text_bqa(doc):
    return (
        "Reason through the question using the context. Put Answer: Yes or "
        "Answer: No on a separate final line.\n\n"
        f"Context: {doc['context']}\nQuestion: {doc['question']}\nReasoning steps:"
    )


def doc_to_text_mcqa(doc):
    options = "\n".join(
        f"{label}: {text}"
        for label, text in zip(doc["labels"], doc["options"], strict=True)
    )
    return (
        "Reason through the question using the context. On a separate final line, "
        "write Answer: followed by the label of the selected option.\n\n"
        f"Context: {doc['context']}\nQuestion: {doc['question']}\n"
        f"Options:\n{options}\nReasoning steps:"
    )


def process_results(doc, results):
    matches = ANSWER_LINE.findall(results[0])
    answer = matches[-1].lower() if matches else None
    return {
        "acc": int(answer == doc["answer"]),
        "parse_failure": int(answer not in doc["labels"]),
    }


def process_bqa_results(doc, results):
    scores = process_results(doc, results)
    scores[f"acc_{doc['answer']}"] = scores["acc"]
    return scores
