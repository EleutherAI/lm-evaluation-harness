import pytest

from lm_eval.tasks.portuguese_bench.assin2_utils import process_results_sts


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [("0,5", 3.0), ("0.5", 3.0), ("4,5", 4.5), ("0.5. Nota: 4", 4.0)],
)
def test_assin2_sts_does_not_score_fractional_digits(prediction, expected):
    result = process_results_sts({"relatedness_score": 2.0}, [prediction])
    assert result["pearsonr"] == (expected, 2.0)
