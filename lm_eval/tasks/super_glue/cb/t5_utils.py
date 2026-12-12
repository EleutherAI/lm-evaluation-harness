def mean_3class_f1(predictions, references):
    labels = ["entailment", "contradiction", "neutral"]
    # T5 uses -1 for unrecognized predictions, outside the three scored classes.
    prediction = labels.index(predictions[0]) if predictions[0] in labels else -1
    return prediction, labels.index(references[0])


def agg_mean_3class_f1(items):
    """Compute the unweighted average of the F1 per class."""
    predictions, references = zip(*items, strict=True)
    metric_str = "fbeta_score"
    metric_fn_kwargs = {
        "beta": 1,
        "labels": range(3),
        "average": "macro",
    }

    def _fn(predictions, references):
        import sklearn.metrics

        metric_fn = getattr(sklearn.metrics, metric_str)
        metric_val = metric_fn(references, predictions, **metric_fn_kwargs)
        return metric_val

    return _fn(predictions, references)
