"""Generation-only metrics shared by the medical QA and summarization tasks."""

import logging
from functools import cache

import numpy as np


logger = logging.getLogger(__name__)


@cache
def _generation_metrics():
    # Loading a task for rolling perplexity only needs the reference text.
    try:
        import evaluate

        bleu = evaluate.load("bleu")
        rouge = evaluate.load("rouge")
        bertscore = evaluate.load("bertscore")
        bleurt = evaluate.load("bleurt", "bleurt-base-512", module_type="metric")

    except ImportError as e:
        raise ModuleNotFoundError(
            "Please install evaluation metrics via pip install evaluate bert-score "
            "rouge_score>=0.1.2 nltk absl-py "
            "git+https://github.com/google-research/bleurt.git"
        ) from e
    except Exception as e:
        raise RuntimeError(
            f"Error loading evaluation metrics: {e}. Please check your installation."
        ) from e
    return bleu, rouge, bertscore, bleurt


def doc_eval(pred, refs):
    bleu, rouge, bertscore, bleurt = _generation_metrics()
    try:
        bleu_results = bleu.compute(predictions=pred, references=refs)
    except Exception:
        logger.exception("Bleu computation failed")
        bleu_results = {"bleu": np.nan}

    try:
        rouge_results = rouge.compute(predictions=pred, references=refs)
    except Exception:
        logger.exception("Rouge computation failed")
        rouge_results = {"rouge1": np.nan, "rouge2": np.nan, "rougeL": np.nan}

    try:
        bleurt_scores = bleurt.compute(predictions=pred, references=refs)["scores"]
    except Exception:
        logger.exception("Bleurt computation failed")
        bleurt_scores = [np.nan]

    try:
        bert_scores = bertscore.compute(predictions=pred, references=refs, lang="en")[
            "f1"
        ]
    except Exception:
        logger.exception("Bert computation failed")
        bert_scores = [np.nan]

    if bleu_results["bleu"] == 0:
        # Sometimes bleu is 0.0 and this breaks the stderr computation.
        bleu_results["bleu"] += 1e-5

    results = {
        "bleu": bleu_results["bleu"],
        "rouge1": rouge_results["rouge1"],
        "rouge2": rouge_results["rouge2"],
        "rougeL": rouge_results["rougeL"],
        "bleurt": np.mean(bleurt_scores),
        "bert_score": np.mean(bert_scores),
    }

    return results
