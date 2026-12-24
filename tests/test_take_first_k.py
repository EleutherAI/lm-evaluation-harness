import pytest

from lm_eval.filters.selection import TakeKFilter


def test_take_first_k_checks_later_documents():
    responses = iter([["a", "b"], ["c"]])
    with pytest.raises(ValueError, match="at least 2"):
        list(TakeKFilter(k=2).apply(responses, []))


def test_take_first_k_accepts_empty_batch_and_preserves_order():
    filt = TakeKFilter(k=2)
    assert list(filt.apply([], [])) == []
    responses = iter([["a", "b", "c"], ["d", "e"]])
    assert list(filt.apply(responses, [])) == [["a", "b"], ["d", "e"]]
