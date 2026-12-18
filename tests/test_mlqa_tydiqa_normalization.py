import unicodedata

import pytest

from lm_eval.tasks.mlqa import utils as mlqa_utils
from lm_eval.tasks.tydiqa import utils as tydiqa_utils


@pytest.mark.parametrize(
    ("lang", "reference", "prediction"),
    [
        ("vi", "Hà Nội", unicodedata.normalize("NFD", "của Hà Nội")),
        ("vi", unicodedata.normalize("NFD", "của Hà Nội"), "Hà Nội"),
        ("hi", "\u095b\u092e\u0940\u0928", "\u091c\u093c\u092e\u0940\u0928"),
        ("es", "el México", unicodedata.normalize("NFD", "México!")),
        ("de", "München", unicodedata.normalize("NFD", "der München")),
        ("ar", "الأردن", unicodedata.normalize("NFD", "الأردن")),
        # U+F90A is a canonical singleton decomposition of U+91D1 (金)
        ("zh", "金", "\uf90a"),
        ("zh", "café店", unicodedata.normalize("NFD", "café店")),
    ],
)
def test_mlqa_normalize_answer_unicode_nfc_equivalence(lang, reference, prediction):
    assert mlqa_utils.exact_match_score(prediction, reference, lang) is True
    assert mlqa_utils.f1_score(prediction, reference, lang) == pytest.approx(1.0)


def test_mlqa_process_results_vietnamese_nfd():
    doc = {"answers": ["Hà Nội"]}
    pred = unicodedata.normalize("NFD", "của Hà Nội.")
    res = mlqa_utils.process_results_vi(doc, [pred])
    assert res["exact_match"] is True
    assert res["f1"] == pytest.approx(1.0)

    doc_nfd_ref = {"answers": [unicodedata.normalize("NFD", "của Hà Nội")]}
    res_nfd_ref = mlqa_utils.process_results_vi(doc_nfd_ref, ["Hà Nội"])
    assert res_nfd_ref["exact_match"] is True
    assert res_nfd_ref["f1"] == pytest.approx(1.0)


def test_mlqa_distinguishes_different_answers():
    assert mlqa_utils.exact_match_score("Huế", "Hà Nội", "vi") is False
    assert mlqa_utils.f1_score("Huế", "Hà Nội", "vi") == 0


@pytest.mark.parametrize(
    ("lang", "reference", "prediction"),
    [
        ("ko", "서울", unicodedata.normalize("NFD", "서울")),
        ("ru", "Йемен", unicodedata.normalize("NFD", "Йемен")),
        ("ru", "ёлка", unicodedata.normalize("NFD", "ёлка")),
        ("fi", "Jyväskylä", unicodedata.normalize("NFD", "Jyväskylä")),
        (
            "bn",
            "\u09a8\u09a6\u09c0\u09df\u09be",
            "\u09a8\u09a6\u09c0\u09af\u09bc\u09be",
        ),
        (
            "bn",
            "\u0995\u09cb\u09a5\u09be\u09df",
            "\u0995\u09c7\u09be\u09a5\u09be\u09af\u09bc",
        ),
        ("ar", "الأردن", unicodedata.normalize("NFD", "الأردن")),
    ],
)
def test_tydiqa_normalize_answer_unicode_nfc_equivalence(lang, reference, prediction):
    assert tydiqa_utils.exact_match_score(prediction, reference, lang) is True
    assert tydiqa_utils.f1_score(prediction, reference, lang) == pytest.approx(1.0)


def test_tydiqa_process_results_korean_nfd():
    doc = {"answers": ["서울"]}
    pred = unicodedata.normalize("NFD", "서울.")
    res = tydiqa_utils.process_results_ko(doc, [pred])
    assert res["exact_match"] is True
    assert res["f1"] == pytest.approx(1.0)

    doc_nfd_ref = {"answers": [unicodedata.normalize("NFD", "서울")]}
    res_nfd_ref = tydiqa_utils.process_results_ko(doc_nfd_ref, ["서울"])
    assert res_nfd_ref["exact_match"] is True
    assert res_nfd_ref["f1"] == pytest.approx(1.0)


def test_tydiqa_distinguishes_different_answers():
    assert tydiqa_utils.exact_match_score("부산", "서울", "ko") is False
    assert tydiqa_utils.f1_score("부산", "서울", "ko") == 0
