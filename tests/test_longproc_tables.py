import pytest

from lm_eval.tasks.longproc.metrics import process_results_html_to_tsv


def score(reference, prediction):
    return process_results_html_to_tsv({"reference_output": reference}, [prediction])


def test_repeated_headers_are_positional():
    table = "city\tvalue\tvalue\nTokyo\t10\t20\nParis\t30\t40"
    result = score(table, f"```tsv\n{table}\n```")
    assert result["score"] == result["extraction_rate"] == 1
    assert score(table, table.replace("10\t20", "20\t10"))["score"] == 0.5


def test_row_membership_keeps_duplicate_weight_and_normalization():
    gold = "city\tn\nTokyo\t10\nParis\t20"
    result = score(gold, "city\tn\nTOKYO!\t10\nTokyo\t10\nRome\t20")
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == 0.5
    assert result["f1"] == pytest.approx(4 / 7)


def test_truncated_last_row_and_wrong_width():
    gold = "city\tn\nTokyo\t10\nParis\t20"
    assert score(gold, gold + "\nRome")["score"] == 1
    assert score(gold, "city\nTokyo")["extraction_rate"] == 0
