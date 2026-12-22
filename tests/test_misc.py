import math
import random

import pytest

import lm_eval.api.metrics as metrics


def test_bootstrapping():
    random.seed(42)
    arr = [random.random() for _ in range(1000)]
    expected = metrics.mean_stderr(arr)
    bootstrapped = metrics.bootstrap_stderr(metrics.mean, arr, iters=100000)

    assert bootstrapped == pytest.approx(expected, abs=1e-4)


def _rolling_loglikelihood_items(n=300, seed=0):
    # (loglikelihood in nats, number of words/bytes) per document
    rnd = random.Random(seed)
    items = []
    for _ in range(n):
        b = rnd.randint(200, 2000)
        items.append((-b * rnd.uniform(0.6, 1.0), b))
    return items


def _ratio_stderr(items):
    # Delta-method standard error of sum(a) / sum(b), without Bessel's
    # correction, to match what the bootstrap estimates.
    n = len(items)
    r = metrics.weighted_mean(items)
    b_bar = sum(b for _, b in items) / n
    resid = sum((a - r * b) ** 2 for a, b in items) / n
    return math.sqrt(resid / n) / b_bar


@pytest.mark.parametrize(
    "metric, transform",
    [
        (metrics.weighted_perplexity, lambda r, se: math.exp(-r) * se),
        (metrics.bits_per_byte, lambda r, se: se / math.log(2)),
    ],
)
def test_rolling_loglikelihood_stderr(metric, transform):
    items = _rolling_loglikelihood_items()
    stderr_fn = metrics.stderr_for_metric(metric, bootstrap_iters=10000)
    assert stderr_fn is not None

    expected = transform(metrics.weighted_mean(items), _ratio_stderr(items))
    assert stderr_fn(items) == pytest.approx(expected, rel=0.05)


def test_brier_score_stderr():
    rnd = random.Random(0)
    items = []
    for _ in range(300):
        k = rnd.choice([3, 4, 5])  # docs may have different numbers of choices
        probs = [rnd.random() for _ in range(k)]
        total = sum(probs)
        items.append((rnd.randrange(k), [p / total for p in probs]))

    stderr_fn = metrics.stderr_for_metric(metrics.brier_score, bootstrap_iters=10000)
    assert stderr_fn is not None

    # Worked out here rather than through `metrics`, so the check is independent:
    # the Brier score of each doc against a one-hot gold vector, then the
    # standard error of their mean, sample standard deviation (n - 1) over sqrt(n).
    per_doc = [
        sum((p - (i == gold)) ** 2 for i, p in enumerate(probs))
        for gold, probs in items
    ]
    n = len(per_doc)
    mu = sum(per_doc) / n
    expected = math.sqrt(sum((x - mu) ** 2 for x in per_doc) / (n - 1)) / math.sqrt(n)
    # Closed form, so it matches to rounding rather than within sampling noise.
    assert stderr_fn(items) == pytest.approx(expected, rel=1e-9)
