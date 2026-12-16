import pytest

from lm_eval.tasks.chartqa.utils import anywhere_accuracy


@pytest.mark.parametrize(
    "reference, prediction, expected",
    [
        ("14", "There are 114 items.", 0.0),
        ("3", "The value is 3.5.", 0.0),
        ("5", "The change is -5%.", 0.0),
        ("29", "Adults ages 18-29 were most likely to say so.", 1.0),
        ("2019", "Sales grew steadily over 2018-2019.", 1.0),
        ("15", "The range is 10-15 percent.", 1.0),
        ("0.9375", "The change is -0.9375.", 0.0),
        ("3", "The value is 2e-3.", 0.0),
        ("19", "COVID-19", 0.0),
        ("1", "The value is 1,000.", 0.0),
        ("9007199254740993", "The total is 9007199254740992.", 0.0),
        ("2", "The value is 2e3.", 0.0),
        ("1000", "The value is 1,000.", 1.0),
        ("-5", "The change is -5%.", 1.0),
        ("0.5", "The value is .5.", 1.0),
        ("0.57", "The difference is 0.57.", 1.0),
        ("62", "The responses were 38% and 62%.", 1.0),
        ("3", "There are 3 series. Final Answer: 13", 0.0),
        ("100", "Final Answer: 105", 1.0),
        ("100", "Final Answer: 106", 0.0),
        ("62%", "Final Answer: 62%", 1.0),
        ("blue", "The tallest bar is blue.", 1.0),
        ("blue", "The tallest bar is red.", 0.0),
    ],
)
def test_anywhere_accuracy(reference, prediction, expected):
    assert anywhere_accuracy([reference], [prediction]) == {
        "anywhere_accuracy": expected
    }
