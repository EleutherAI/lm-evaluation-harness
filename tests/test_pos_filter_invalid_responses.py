import pytest

from lm_eval.api.registry import get_filter
from lm_eval.filters.extraction import POSFilter


@pytest.mark.parametrize(
    "response", [None, 0, {}, ["not-a-pair"], [("token",)], [("token", None)]]
)
def test_malformed_pos_output_uses_configured_fallback(response):
    filt = get_filter("regex_pos")(fallback=["missing"])
    assert list(filt.apply([[response]], [{}])) == [[["missing"]]]


def test_pos_filter_preserves_valid_token_tag_pairs_and_output_order():
    filt = POSFilter()
    responses = [[[("the", "DET"), ("cat", "NOUN")], None], ["[('sang', 'VERB')]"]]
    assert list(filt.apply(responses, [{}, {}])) == [
        [["DET", "NOUN"], ["invalid"]],
        [["VERB"]],
    ]
