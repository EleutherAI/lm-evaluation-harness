from functools import partial
from math import sqrt

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from lm_eval.utils import softmax


def _prompt(text):
    return (
        "Decide whether the text between the === markers introduces a factual "
        "error or conflicts with the context.\n\n"
        f"Text: {text}\n\n"
        "A. Not hallucinated\nB. Hallucinated\nAnswer:"
    )


def doc_to_text_offline(doc):
    return _prompt(" ".join(doc["replaced"].split()))


def doc_to_text_online(doc):
    _, end = doc["replaced_ids"]
    return _prompt(" ".join(doc["replaced"].split()[: end + 1]))


def process_results(doc, results):
    scores = [score for score, _ in results]
    prediction = int(scores[1] > scores[0])
    probability = float(softmax(scores)[1])
    gold = doc["hallucination"]
    pair = (gold, prediction)
    return {
        "acc": int(prediction == gold),
        "g_mean": pair,
        "brier": (probability - gold) ** 2,
        "roc_auc": (gold, probability),
        "precision_not_hallucinated": pair,
        "recall_not_hallucinated": pair,
        "f1_not_hallucinated": pair,
        "precision_hallucinated": pair,
        "recall_hallucinated": pair,
        "f1_hallucinated": pair,
    }


def _class_score(items, *, metric, label):
    golds, predictions = zip(*items, strict=True)
    return metric(golds, predictions, pos_label=label, zero_division=0)


precision_not_hallucinated = partial(_class_score, metric=precision_score, label=0)
recall_not_hallucinated = partial(_class_score, metric=recall_score, label=0)
f1_not_hallucinated = partial(_class_score, metric=f1_score, label=0)
precision_hallucinated = partial(_class_score, metric=precision_score, label=1)
recall_hallucinated = partial(_class_score, metric=recall_score, label=1)
f1_hallucinated = partial(_class_score, metric=f1_score, label=1)


def g_mean(items):
    golds, predictions = zip(*items, strict=True)
    specificity, sensitivity = recall_score(
        golds, predictions, labels=[0, 1], average=None, zero_division=0
    )
    return sqrt(specificity * sensitivity)


def roc_auc(items):
    golds, probabilities = zip(*items, strict=True)
    if len(set(golds)) < 2:
        return float("nan")
    return roc_auc_score(golds, probabilities)
