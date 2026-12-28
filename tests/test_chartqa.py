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


@pytest.mark.parametrize(
    "reference, prediction, expected",
    [
        ("No", "My answer is No.", 1.0),
        ("No", "My answer is NO", 1.0),
        ("No", "My answer is Not sure.", 0.0),
        ("No", "My answer is None of the above.", 0.0),
        ("No", "My answer WAS NO, based on the chart.", 1.0),
        ("No", "My answer was November.", 0.0),
        ("A", "The options are Asia and Europe.", 0.0),
        ("A", "The correct option follows.\n\nA", 1.0),
        ("A", "The correct option follows.\n\nAsia", 0.0),
        ("No", "My analysis no conclusion", 0.0),
        ("New York", "I choose NEW YORK. Here's why.", 1.0),
        ("New York", "The largest category is New Yorkville.", 0.0),
        ("C++", "The language is C++, based on the chart.", 1.0),
        ("No", "My answer is No. Final Answer: Yes", 0.0),
    ],
)
def test_anywhere_text_answer_boundaries(reference, prediction, expected):
    assert anywhere_accuracy([reference], [prediction]) == {
        "anywhere_accuracy": expected
    }


@pytest.mark.parametrize(
    "prediction, expected",
    [
        ("The value is 1,000.", 1.0),
        ("The value is 1000.", 1.0),
        ("The value is 1000%.", 1.0),
        ("The value is 1000. Final Answer: 700", 0.0),
    ],
)
def test_anywhere_numeric_answer(prediction, expected):
    assert anywhere_accuracy(["1000"], [prediction]) == {"anywhere_accuracy": expected}
