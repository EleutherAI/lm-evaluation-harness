from lm_eval.api import squad_metrics
from lm_eval.tasks.mlqa.utils import process_results_lang


def process_results_qa(doc, results):
    preds = results[0]
    reference = doc["answers"]["text"][0]
    f1_sum = squad_metrics.compute_f1(reference, preds)
    exact_match = squad_metrics.compute_exact(reference, preds)
    return {"f1": f1_sum, "exact_match": exact_match}


def process_results_vi(doc, results):
    return process_results_lang(doc, results, "vi")


def process_results_zh(doc, results):
    return process_results_lang(doc, results, "zh")
