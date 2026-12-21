import pytest

from lm_eval.tasks.french_bench.utils import (
    _rouge_tokenize,
    exact,
    f1,
    normalize_answer,
)


@pytest.mark.parametrize(
    "prediction, gold",
    [
        # control: articles were already removed
        ("la ville de Paris", "ville de Paris"),
        # the elided article l' is removed like le/la
        ("l'Empire romain", "Empire romain"),
        ("l'eau", "eau"),
        # both apostrophe styles are standard French and must agree
        ("l'Empire romain", "l’Empire romain"),
        ("d'Artagnan", "d’Artagnan"),
        # guillemets are punctuation, with or without narrow no-break spaces
        ("«Les Misérables»", "Les Misérables"),
        ("« Les Misérables »", "Les Misérables"),
    ],
)
def test_equivalent_french_answers_match(prediction, gold):
    assert exact([prediction], [gold]) == 1
    assert f1([prediction], [gold]) == 1


@pytest.mark.parametrize(
    "text, expected",
    [
        # deleting the apostrophe used to glue the article to the next word
        ("l'imitation du Christ", "imitation du christ"),
        ("d'une école", "d école"),
        # accents stay significant
        ("Été", "été"),
    ],
)
def test_normalize_answer(text, expected):
    assert normalize_answer(text) == expected


@pytest.mark.parametrize(
    "prediction, gold",
    [
        ("Paris", "Pariss"),
        ("l'eau", "leau"),
        ("été", "ete"),
    ],
)
def test_different_answers_do_not_match(prediction, gold):
    assert exact([prediction], [gold]) == 0


def test_rouge_tokenizer_keeps_accented_words():
    assert _rouge_tokenize("Quel député a été élu à Lyon ?") == [
        "quel",
        "député",
        "a",
        "été",
        "élu",
        "à",
        "lyon",
    ]
    # "élu" must not reduce to the unrelated word "lu"
    assert "lu" not in _rouge_tokenize("Il a été élu.")
