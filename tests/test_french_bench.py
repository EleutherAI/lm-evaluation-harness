import pytest

from lm_eval.tasks.french_bench.utils import (
    _french_rouge_tokenizer,
    exact,
    f1,
    normalize_answer,
    rouge1_agg,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("la ville de Paris", "ville de paris"),
        ("l'Empire romain", "empire romain"),
        ("l\u2019Empire romain", "empire romain"),
        ("d'Artagnan", "artagnan"),
        ("d\u2019Artagnan", "artagnan"),
        ("\u00abLes Mis\u00e9rables\u00bb", "mis\u00e9rables"),
        ("l'eau", "eau"),
        ("l'imitation du Christ", "imitation du christ"),
        ("d'une pierre", "pierre"),
    ],
)
def test_french_bench_normalize_answer(text, expected):
    assert normalize_answer(text) == expected


def test_french_bench_exact_and_f1_apostrophe_equivalence():
    assert exact(["l'Empire romain"], ["Empire romain"]) == 1
    assert exact(["l'Empire romain"], ["l\u2019Empire romain"]) == 1
    assert exact(["d'Artagnan"], ["d\u2019Artagnan"]) == 1
    assert exact(["\u00abLes Mis\u00e9rables\u00bb"], ["Les Mis\u00e9rables"]) == 1
    assert f1(["l'eau"], ["eau"]) == 1.0


def test_french_bench_rouge_unicode_tokenizer():
    assert _french_rouge_tokenizer("Quel d\u00e9put\u00e9 a \u00e9t\u00e9 \u00e9lu \u00e0 Lyon ?") == [
        "quel",
        "d\u00e9put\u00e9",
        "a",
        "\u00e9t\u00e9",
        "\u00e9lu",
        "\u00e0",
        "lyon",
    ]
    score = rouge1_agg([("Il a lu.", "Il a \u00e9t\u00e9 \u00e9lu.")])
    assert score == pytest.approx(4 / 7, rel=1e-4)
