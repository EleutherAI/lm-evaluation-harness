from lm_eval.tasks.xquad.utils import process_results_vi, process_results_zh


def test_xquad_zh_uses_character_aware_normalization():
    doc = {"answers": ["北京大学"]}

    result = process_results_zh(doc, ["北京 大学"])

    assert result == {"exact_match": 1, "f1": 1.0}


def test_xquad_vi_uses_language_aware_normalization():
    doc = {"answers": ["những con mèo"]}

    result = process_results_vi(doc, ["con mèo"])

    assert result == {"exact_match": 1, "f1": 1.0}
