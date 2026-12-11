import pytest

from lm_eval.tasks.chartqa.utils import anywhere_accuracy


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ("The largest category is New York", 1.0),
        ("The largest category IS NEW YORK", 1.0),
        ("The largest category is London", 0.0),
        ("It was New York. Final Answer: London", 0.0),
    ],
)
def test_anywhere_text_answer(prediction, expected):
    result = anywhere_accuracy(["New York"], [prediction])
    assert result == {"anywhere_accuracy": expected}
