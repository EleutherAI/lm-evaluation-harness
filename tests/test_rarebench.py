import pytest

from lm_eval.tasks.rarebench import utils


PKU = ["苯丙酮尿症/Phenylketonuria; PKU;/Phenylketonuria/Phenylketonuria"]
RESTRICTIVE = ["Cardiomyopathy, familial restrictive, 1"]
SPG4 = ["Spastic paraplegia 4, autosomal dominant"]


@pytest.mark.parametrize(
    "response, disease_names, expected",
    [
        # names, abbreviations, accents and possessives
        ("1. Galactosemia\n2. Phenylketonuria", PKU, 2),
        ("1. **PKU**: a metabolic disorder", PKU, 1),
        ("1. Behcet's disease", ["Behçet disease/Behcet syndrome"], 1),
        # OMIM titles are inverted
        ("1. Familial restrictive cardiomyopathy", RESTRICTIVE, 1),
        ("1. Dilated cardiomyopathy", RESTRICTIVE, None),
        # a missing subtype number is accepted, a different one is not
        ("1. Autosomal dominant spastic paraplegia", SPG4, 1),
        ("1. Autosomal dominant spastic paraplegia 4", SPG4, 1),
        ("1. Parkinson disease type 2", ["Parkinson disease 7"], None),
        # a subtype number is not dropped when only a symptom would be left
        ("1. Thrombocytopenia", ["Thrombocytopenia 3"], None),
        # a disease named only in the explanation does not count
        ("1. Galactosemia: unlike phenylketonuria, ...", PKU, None),
        # an introduction is skipped, and unnumbered lists are accepted
        ("Phenylketonuria is unlikely.\n\n1. Galactosemia", PKU, None),
        ("Galactosemia\nPhenylketonuria", PKU, 2),
        # a list on one line is ranked, a sentence is not a diagnosis
        ("Gout, Galactosemia, Phenylketonuria", PKU, 3),
        (
            "1. " + "The patient has many symptoms " * 5 + "of phenylketonuria",
            PKU,
            None,
        ),
        # only the first ten answers count
        ("\n".join([f"{i}. Gout" for i in range(1, 11)] + ["11. PKU"]), PKU, None),
        ("", PKU, None),
    ],
)
def test_find_rank(response, disease_names, expected):
    assert utils._find_rank(response, disease_names) == expected


def test_process_results():
    doc = {"disease_names": PKU}
    assert utils.process_results(doc, ["1. Gout\n2. PKU"]) == {
        "recall_at_1": 0.0,
        "recall_at_3": 1.0,
        "recall_at_10": 1.0,
    }


@pytest.mark.parametrize(
    "reply, expected",
    [("2", (0.0, 1.0, 1.0)), ("10", (0.0, 0.0, 1.0)), ("No", (0.0,) * 3)],
)
def test_process_results_llm_judged(monkeypatch, reply, expected):
    monkeypatch.setattr(utils, "_judge", lambda prediction, reference: reply)
    scores = utils.process_results_llm_judged({"disease_names": PKU}, ["1. PKU"])
    assert tuple(scores.values()) == expected
