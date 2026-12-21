import ast
from pathlib import Path

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.utils import apply_template


CONFIG = (
    Path(__file__).parents[1] / "lm_eval/tasks/french_bench/french_bench_vocab.yaml"
)


def choices(question):
    doc = {
        "question": question,
        "answerA": "du froid",
        "answerB": "de l'eau",
        "answerC": "de la chaleur",
        "answerD": "du gaz",
    }
    return ast.literal_eval(apply_template(load_yaml(CONFIG)["doc_to_choice"], doc))


def test_answer_fills_the_gap():
    assert choices("Un frigo produit <...> en continu") == [
        "Un frigo produit du froid en continu",
        "Un frigo produit de l'eau en continu",
        "Un frigo produit de la chaleur en continu",
        "Un frigo produit du gaz en continu",
    ]


def test_answer_follows_a_question_without_a_gap():
    assert choices("Un appareil frigofique produit") == [
        "Un appareil frigofique produit du froid",
        "Un appareil frigofique produit de l'eau",
        "Un appareil frigofique produit de la chaleur",
        "Un appareil frigofique produit du gaz",
    ]
