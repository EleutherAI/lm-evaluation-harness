import pytest

from lm_eval.tasks.xcopa.utils import convert_choice_tr, doc_to_choice_tr


@pytest.mark.parametrize(
    "choice, expected",
    [
        # dotless capital I lowercases to dotless ı
        ("Işık söndü.", "ışık söndü."),
        # dotted capital İ lowercases to plain i, with no combining dot
        ("İp koptu.", "ip koptu."),
        # every other first letter is lowercased as before
        ("Kapı açıldı.", "kapı açıldı."),
        ("Çocuk güldü.", "çocuk güldü."),
    ],
)
def test_xcopa_tr_convert_choice(choice, expected):
    assert convert_choice_tr(choice) == expected


def test_xcopa_tr_doc_to_choice():
    doc = {"choice1": "Işık söndü.", "choice2": "İp koptu."}
    assert doc_to_choice_tr(doc) == ["ışık söndü.", "ip koptu."]
