import pytest

from lm_eval.tasks.score.agi_eval import utils_agieval
from lm_eval.tasks.score.utils import translate_model_answer_to_labels


@pytest.mark.parametrize(
    ("template", "valid", "invalid"),
    [
        ("{numeral}: {option}", "5", "6"),
        ("{roman_numeral}: {option}", "V", "VI"),
    ],
)
def test_unavailable_numeral_is_an_incorrect_prediction(template, valid, invalid):
    doc = {
        "question_id": 3,
        "prompt_id": 0,
        "answer_index": 4,
        "options_format": template,
    }

    def process(answer):
        return utils_agieval.prompt_robustness_process_results(
            doc, [f"The best answer is ({answer})"]
        )

    correct = process(valid)
    wrong = process(invalid)
    assert correct["consistency_rate"] == (3, 0, "E", "E")
    assert wrong["consistency_rate"] == (3, 0, invalid, "E")
    assert (
        utils_agieval.per_prompt_accuracy_0(
            [correct["0_accuracy"], wrong["0_accuracy"]]
        )
        == 0.5
    )


@pytest.mark.parametrize(
    ("answer", "template", "expected"),
    [
        ("10", "{numeral}", "J"),
        ("x", "{roman_numeral}", "J"),
        ("11", "{numeral}", "11"),
        ("i", "{letter}", "I"),
    ],
)
def test_ten_option_labels_and_unknown_answers(answer, template, expected):
    labels = list("ABCDEFGHIJ")
    assert translate_model_answer_to_labels(answer, labels, template) == expected
