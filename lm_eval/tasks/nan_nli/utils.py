from statistics import mean

from sklearn.metrics import f1_score


LABELS = ("entailment", "neutral", "contradiction")


def doc_to_target(doc):
    return LABELS.index(doc["label"])


def process_results(doc, results):
    gold = doc_to_target(doc)
    prediction = max(range(len(results)), key=lambda index: results[index][0])
    correct = gold == prediction
    return {
        "acc": int(correct),
        "f1_weighted": (gold, prediction),
        "binary_f1": (LABELS[gold] == "entailment", LABELS[prediction] == "entailment"),
        "strict_acc": (doc["premise"], correct),
    }


def weighted_f1(items):
    golds, predictions = zip(*items, strict=True)
    return f1_score(golds, predictions, average="weighted", zero_division=0)


def strict_accuracy(items):
    premise_correct = {}
    for premise, correct in items:
        premise_correct[premise] = premise_correct.get(premise, True) and correct
    return mean(premise_correct.values())
