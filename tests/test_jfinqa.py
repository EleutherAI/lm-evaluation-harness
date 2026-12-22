import pytest

from lm_eval.tasks.jfinqa.utils import process_results


@pytest.mark.parametrize(
    "gold, reply, expected",
    [
        # Rows from the dataset, answered with the unrounded value to two decimals.
        ("1.1%", "1.14%", 1.0),  # nr_147: 1.1388
        ("-2.2%", "-2.24%", 1.0),  # nr_160: -2.2432
        ("3.6ポイント", "3.55ポイント", 1.0),  # nr_194: 3.5521
        # Wrong answers still score 0.
        ("1.1%", "1.16%", 0.0),
        ("1.1%", "-1.14%", 0.0),
        ("3.56%", "3.6%", 0.0),  # less precise than the gold
        ("10.0%", "10.5%", 0.0),
        ("4", "3.9", 0.0),
    ],
)
def test_numerical_match_allows_for_rounded_gold(gold, reply, expected):
    assert process_results({"answer": gold}, [reply])["numerical_match"] == expected
