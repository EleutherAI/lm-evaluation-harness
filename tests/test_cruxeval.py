from unittest.mock import patch

import pytest

from lm_eval.tasks.cruxeval import utils


@pytest.mark.parametrize("k", [5, [1, 5], 0, -1])
def test_pass_at_k_rejects_invalid_k_before_scoring(k):
    with patch.object(utils, "check_correctness", return_value=False) as check:
        with pytest.raises(ValueError, match="Cannot compute pass@"):
            utils.pass_at_k(["a", "b"], [["wrong"] * 5, ["wrong"] * 2], k=k)
        check.assert_not_called()


def test_pass_at_k_accepts_exactly_k_predictions():
    with patch.object(utils, "check_correctness", side_effect=[True, False, False]):
        scores = utils.pass_at_k(["a"], [["right", "wrong", "wrong"]], k=[1, 3])
    assert scores == pytest.approx({"pass@1": 1 / 3, "pass@3": 1.0})
