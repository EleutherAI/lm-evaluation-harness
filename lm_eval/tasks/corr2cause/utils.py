from sklearn.metrics import precision_score, recall_score


def process_results(doc, results):
    gold = doc["label"]
    prediction = max(range(len(results)), key=lambda index: results[index][0])
    pair = (gold, prediction)
    return {
        "f1": pair,
        "precision": pair,
        "recall": pair,
        "acc": float(gold == prediction),
    }


def precision(items):
    golds, predictions = zip(*items, strict=True)
    return float(precision_score(golds, predictions, zero_division=0))


def recall(items):
    golds, predictions = zip(*items, strict=True)
    return float(recall_score(golds, predictions, zero_division=0))
