from sklearn.metrics import f1_score


def macro_f1(items):
    golds, predictions = zip(*items, strict=True)
    return float(
        f1_score(golds, predictions, labels=[0, 1, 2], average="macro", zero_division=0)
    )
