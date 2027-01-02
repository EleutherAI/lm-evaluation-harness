import pytest

from lm_eval.tasks.rarebench import utils


PKU = ["苯丙酮尿症/Phenylketonuria; PKU;/Phenylketonuria/Phenylketonuria"]
RESTRICTIVE = ["Cardiomyopathy, familial restrictive, 1"]
SPG4 = ["Spastic paraplegia 4, autosomal dominant"]
GA1 = ["Glutaric acidemia type I; GA-I"]
OTC = ["Ornithine transcarbamylase deficiency; OTCD"]
CDG = ["PMM2-CDG/Congenital disorder of glycosylation, type Ia"]
PCD = ["Primary carnitine deficiency; PCD"]
FANCI = ["Fanconi anemia, complementation group I"]
SPAX8 = ["Spastic ataxia 8, autosomal recessive, with leukodystrophy"]
NPB = ["Niemann-Pick disease type B; NPD-B"]
CSB = ["Cockayne syndrome, type B"]
GPA = ["Granulomatosis with polyangiitis"]
TEN = ["Gout", "Galactosemia", "Phenylketonuria"] + ["Cystinuria"] * 7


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
        ("1. Spastic paraplegia type 4", SPG4, 1),
        ("1. Spastic paraplegia 7", SPG4, None),
        ("1. Hereditary spastic paraplegia 4", SPG4, 1),
        ("1. Niemann-Pick disease", NPB, 1),
        ("1. Niemann-Pick disease type B", NPB, 1),
        ("1. Niemann-Pick disease type C", NPB, None),
        ("1. Niemann-Pick disease type C1", NPB, None),
        ("1. Cockayne syndrome A", CSB, None),
        ("1. Cockayne syndrome A (CSA)", CSB, None),
        ("1. Cockayne syndrome B", CSB, 1),
        ("1. Cockayne syndrome type B, a DNA repair disorder", CSB, 1),
        ("1. Cockayne syndrome type A, a DNA repair disorder", CSB, None),
        ("1. MSA-C", ["Multiple system atrophy; MSA"], 1),
        # without the number, the start of a title must be the whole answer
        ("1. Spastic ataxia", SPAX8, 1),
        ("1. Spastic ataxia of Charlevoix-Saguenay", SPAX8, None),
        ("1. Diarrhea", ["Diarrhea 3, secretory sodium, congenital"], None),
        # a subtype number is not dropped when only a symptom would be left
        ("1. Thrombocytopenia", ["Thrombocytopenia 3"], None),
        # a disease named only in the explanation does not count
        ("1. Galactosemia: unlike phenylketonuria, ...", PKU, None),
        # an introduction is skipped, and unnumbered lists are accepted
        ("Phenylketonuria is unlikely.\n\n1. Galactosemia", PKU, None),
        ("Galactosemia\nPhenylketonuria", PKU, 2),
        # a list on one line is ranked, a sentence is not a diagnosis
        ("Gout, Galactosemia, Phenylketonuria", PKU, 3),
        ("Gout, 3-Methylglutaconic aciduria, Phenylketonuria", PKU, 3),
        ("Most likely conditions:\nGout\nPhenylketonuria", PKU, 2),
        (
            "1. " + "The patient has many symptoms " * 5 + "of phenylketonuria",
            PKU,
            None,
        ),
        ("1. Phenylketonuria, " + "given the symptoms " * 10, PKU, 1),
        ("1. Gout, " + "unlike the symptoms of phenylketonuria " * 5, PKU, None),
        ("1. Cockayne syndrome, type A, " + "given the symptoms " * 10, CSB, None),
        ("1. Cockayne syndrome, type B, " + "given the symptoms " * 10, CSB, 1),
        # only the first ten answers count
        ("\n".join([f"{i}. Gout" for i in range(1, 11)] + ["11. PKU"]), PKU, None),
        ("\n".join([f"{i}. Gout" for i in range(1, 10)] + ["10. PKU"]), PKU, 10),
        ("1. PKU\n2. PKU", PKU, 1),
        ("", PKU, None),
        (" \n\t", PKU, None),
        ("1. PKU", [], None),
        ("1. PKU", ["苯丙酮尿症"], None),
        # an abbreviation, a likelihood or a synonym in brackets
        ("1. Ornithine transcarbamylase (OTC) deficiency", OTC, 1),
        ("1. OTC deficiency", OTC, 1),
        ("1. Phenylketonuria (60%)", PKU, 1),
        ("1. Phenylketonuria 60%", PKU, 1),
        ("1. Phenylalanine hydroxylase deficiency (phenylketonuria)", PKU, 1),
        # Roman and Arabic numbers are the same subtype, in either direction
        ("1. Glutaric acidemia type 1", GA1, 1),
        ("1. Glutaric aciduria type 1 (GA1)", GA1, 1),
        ("1. Glutaric acidemia type II", GA1, None),
        ("1. Glutaric acidemia (type 2)", GA1, None),
        ("1. Glutaric acidemia (GA) type II", GA1, None),
        ("1. Glutaric acidemia (GA) type I", GA1, 1),
        ("1. Congenital disorder of glycosylation (CDG) type Ib", CDG, None),
        ("1. Congenital disorders of glycosylation", CDG, 1),
        ("1. Fanconi anemia, complementation group A", FANCI, None),
        ("1. Glycogen storage disease type 1a", ["Glycogen storage disease Ia"], 1),
        ("1. X-linked ichthyosis", ["Ichthyosis, X-linked"], 1),
        # a bare "glutaric aciduria" is a listed symptom, not the diagnosis
        ("1. Glutaric aciduria", GA1, None),
        # British spelling and Greek letters
        ("1. Isovaleric acidaemia", ["Isovaleric acidemia"], 1),
        ("1. β-ketothiolase deficiency", ["Beta-ketothiolase deficiency"], 1),
        # another disease whose name contains the reference
        ("1. Eosinophilic granulomatosis with polyangiitis", GPA, None),
        ("1. Non-PKU hyperphenylalaninemia", PKU, None),
        ("1. Mucopolysaccharidosis type IVA", ["Isovaleric acidemia; IVA"], None),
        ("1. Pyruvate carboxylase (PC) deficiency", PCD, None),
        ("1. Galactosemia—can resemble phenylketonuria", PKU, None),
        ("1. MPS IVA", ["Isovaleric acidemia; IVA"], None),
        # one diagnosis is not split at its comma
        ("1. Tyrosinemia, type I", ["Tyrosinemia, type I"], 1),
        ("1. Citrullinemia, type II, adult-onset", ["Citrullinemia, type I"], None),
        # a first line ending in a colon can be a diagnosis
        ("**Phenylketonuria (PKU):**\nLow enzyme activity", PKU, 1),
    ],
)
def test_find_rank(response, disease_names, expected):
    assert utils._find_rank(response, disease_names) == expected


@pytest.mark.parametrize(
    "response",
    [
        "\n".join(f"{i}. {name}" for i, name in enumerate(TEN, 1)),
        "\n".join(f"{i} - {name}" for i, name in enumerate(TEN, 1)),
        "\n".join(f"{i}. **Diagnosis:** {name}" for i, name in enumerate(TEN, 1)),
        "    " + "\n".join(f"{i}. {name}" for i, name in enumerate(TEN, 1)),
        "\n".join(f"{i}. {name}\n   1. Reason" for i, name in enumerate(TEN, 1)),
        "1. Gout\n" + "\n".join(f"   {i}. {TEN[i - 1]}" for i in range(2, 11)),
        "The top 10 are:\n" + "\n".join(f"- {name}" for name in TEN),
        "```\n" + "\n".join(TEN) + "\n```",
        " ".join(f"{i}. {name}" for i, name in enumerate(TEN, 1)),
        ";".join(TEN),
        ",".join(TEN),
    ],
)
def test_list_formats(response):
    assert utils._find_rank(response, PKU) == 3


@pytest.mark.parametrize(
    "process", [utils.process_results, utils.process_results_llm_judged]
)
def test_missing_response(process):
    assert set(process({"disease_names": PKU}, [None]).values()) == {0.0}


def test_process_results():
    doc = {"disease_names": PKU}
    assert utils.process_results(doc, ["1. Gout\n2. PKU"]) == {
        "recall_at_1": 0.0,
        "recall_at_3": 1.0,
        "recall_at_10": 1.0,
    }


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("2", (0.0, 1.0, 1.0)),
        ("10", (0.0, 0.0, 1.0)),
        ("3 (No other match)", (0.0, 1.0, 1.0)),
        ("No", (0.0,) * 3),
        ("no.", (0.0,) * 3),
        ("11", (0.0,) * 3),
        ("1-10", (0.0,) * 3),
        ("None of the 10", (0.0,) * 3),
        ("<think>1 is not it, 2 matches.</think>\n\n2", (0.0, 1.0, 1.0)),
        ("否", (0.0,) * 3),
        ("Not in the top 10", (0.0,) * 3),
        ("", (0.0,) * 3),
    ],
)
def test_process_results_llm_judged(monkeypatch, reply, expected):
    monkeypatch.setattr(utils, "_judge", lambda prediction, reference: reply)
    scores = utils.process_results_llm_judged({"disease_names": PKU}, ["1. PKU"])
    assert tuple(scores.values()) == expected


def test_judge_model_is_required(monkeypatch):
    monkeypatch.delenv("RAREBENCH_JUDGE_MODEL", raising=False)
    with pytest.raises(ValueError, match="RAREBENCH_JUDGE_MODEL"):
        utils.process_results_llm_judged({"disease_names": PKU}, ["1. PKU"])
