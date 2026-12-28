from lm_eval.api import squad_metrics
from lm_eval.tasks.mlqa.utils import process_results_lang


def process_results_qa(doc, results):
    preds = results[0]
    reference = doc["answers"]["text"][0]
    f1_sum = squad_metrics.compute_f1(reference, preds)
    exact_match = squad_metrics.compute_exact(reference, preds)
    return {"f1": f1_sum, "exact_match": exact_match}


def process_results_hi(doc, results):
    """Score Hindi answers with MLQA's Hindi normalizer.

    The SQuAD normalizer only strips ASCII punctuation, so a correct answer
    ending in a danda ("।") or double danda ("॥") scored 0. XQuAD rows keep
    the gold answers under ``answers["text"]``, unlike MLQA's processed docs.
    """
    scores = process_results_lang({"answers": doc["answers"]["text"]}, results, "hi")
    return {"f1": scores["f1"], "exact_match": int(scores["exact_match"])}
