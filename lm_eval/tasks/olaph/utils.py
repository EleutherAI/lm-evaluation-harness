import datasets
import numpy as np

from lm_eval.tasks._medical_generation import doc_eval


def doc_to_text(doc) -> str:
    return doc["Question"]


def doc_to_target(doc) -> str:
    return doc["Free_form_answer"]


def process_docs(dataset: datasets.Dataset):
    def _helper(doc):
        return doc

    num_entries = len(dataset)
    one_percent_index = int(0.1 * num_entries)

    # Select the first 1% of instances
    filtered_dataset = dataset.select(range(one_percent_index))

    return filtered_dataset.map(_helper)


def process_results(doc, results):
    pred, refs = [results[0]], [doc_to_target(doc)]

    if len(refs[0]) < 10 or len(pred[0]) < 10:
        return {
            "bleu": np.nan,
            "rouge1": np.nan,
            "rouge2": np.nan,
            "rougeL": np.nan,
            "bleurt": np.nan,
            "bert_score": np.nan,
        }

    results = doc_eval(pred, refs)

    return {
        "bleu": results["bleu"],
        "rouge1": results["rouge1"],
        "rouge2": results["rouge2"],
        "rougeL": results["rougeL"],
        "bleurt": results["bleurt"],
        "bert_score": results["bert_score"],
    }
