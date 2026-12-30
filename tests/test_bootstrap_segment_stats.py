import random

import pytest

from lm_eval.api.metrics import (
    _bootstrap_internal,
    _segment_stats,
    bleu,
    chrf,
    chrfpp,
    mean,
    ter,
)


WORDS = [
    "the",
    "a",
    "cat",
    "sat",
    "on",
    "mat",
    ".",
    ",",
    "Paris",
    "42",
    "it's",
    "naïve",
]


def _items(n_refs):
    rnd = random.Random(0)

    def sentence():
        return " ".join(rnd.choices(WORDS, k=rnd.randint(0, 12)))

    items = []
    for _ in range(40):
        refs = [sentence() for _ in range(n_refs or 1)]
        items.append((refs if n_refs else refs[0], sentence()))
    return items


@pytest.mark.parametrize("n_refs", [0, 1, 3])
@pytest.mark.parametrize("metric", [bleu, chrf, chrfpp, ter])
def test_segment_stats_replicates_match_string_replicates(metric, n_refs):
    xs = _items(n_refs)
    scorer, stats = _segment_stats(metric, xs)

    expected = _bootstrap_internal(metric, 25)((3, xs))
    assert _bootstrap_internal(scorer, 25)((3, stats)) == expected


def test_segment_stats_skips_other_inputs():
    assert _segment_stats(mean, [1.0, 0.0]) is None
    # reference counts differ, so the formatted references depend on the resample
    assert _segment_stats(bleu, [(["a", "b"], "a"), (["a"], "a")]) is None
    assert _segment_stats(bleu, [(["a"], "a"), ("a", "a")]) is None
