import datasets
import pytest

from lm_eval.tasks.catalan_bench.cieacova import utils


@pytest.mark.parametrize(
    "options, answers, expected",
    [
        (["a", "b", "c"], ["b"], [1]),
        (["a", "b", "c"], ["a", "c"], [0, 2]),
        # case, trailing full stop and inner whitespace
        (["AUGMENTS", "RETALLADES"], ["retallades"], [1]),
        (["No ho sé.", "Potser demà."], ["Potser demà"], [1]),
        (["si no", "tant  si\tplou"], ["tant si plou"], [1]),
        # each answer is matched on its own
        (["a", "B", "c"], ["a", "b"], [0, 1]),
        # an exact match wins when options differ only in case
        (["valencià", "Valencià"], ["Valencià"], [1]),
        # ... and without one there is no way to tell them apart
        (["valencià", "Valencià"], ["VALENCIÀ"], []),
        (["a", "b"], ["c"], []),
        (["a", "b"], [], []),
    ],
)
def test_find_correct_indices(options, answers, expected):
    assert utils._find_correct_indices(options, answers) == expected


def test_process_docs_drops_questions_without_a_usable_answer(monkeypatch):
    monkeypatch.setattr(utils, "_get_choice_fewshot_map", dict)
    dataset = datasets.Dataset.from_dict(
        {
            "Instrucción": ["Tria l'opció correcta."] * 3,
            "Pregunta": ["no answer", "answer not an option", "good"],
            "Opciones": [["a", "b"], ["a", "b"], ["A", "B"]],
            "Respuesta": [[], ["c"], ["b"]],
        }
    )

    docs = utils.process_docs(dataset)

    assert docs["Pregunta"][:] == ["good"]
    assert docs["parsed_respuesta"][:] == [[1]]
