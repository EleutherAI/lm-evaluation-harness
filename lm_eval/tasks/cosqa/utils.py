from functools import partial
from statistics import mean

from sklearn.metrics import f1_score, precision_score, recall_score


def process_results(doc, results):
    gold = doc["label"]
    predicted = int(results[1][0] > results[0][0])
    pair = (gold, predicted)
    return {
        "acc": int(gold == predicted),
        "precision": pair,
        "recall": pair,
        "f1": pair,
        "acc_and_f1": pair,
    }


def _score(metric, items):
    golds, predictions = zip(*items, strict=True)
    return metric(golds, predictions, zero_division=0)


precision = partial(_score, precision_score)
recall = partial(_score, recall_score)
f1 = partial(_score, f1_score)


def acc_and_f1(items):
    accuracy = mean(gold == predicted for gold, predicted in items)
    return (accuracy + f1(items)) / 2
