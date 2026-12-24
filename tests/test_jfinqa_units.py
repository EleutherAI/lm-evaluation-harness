import pytest

from lm_eval.tasks.jfinqa.utils import doc_to_text, process_results


def _score(gold, reply):
    doc = {"answer": gold, "scale": "百万円"}
    return process_results(doc, [reply])["numerical_match"]


def test_prompt_states_table_unit():
    doc = {
        "scale": "百万円",
        "table_headers": ["", "2024年3月期"],
        "table_rows": [["売上高", "2,960,916"]],
        "question": "売上高はいくらか。",
    }
    assert doc_to_text(doc) == (
        "(単位: 百万円)\n"
        "|  | 2024年3月期 |\n"
        "| --- | --- |\n"
        "| 売上高 | 2,960,916 |\n\n"
        "Question: 売上高はいくらか。\nAnswer:"
    )


# The unit of the second gold is given by the table's scale only.
@pytest.mark.parametrize("gold", ["3,234百万円", "3,234"])
@pytest.mark.parametrize(
    "reply, expected",
    [
        ("3,234百万円", 1.0),
        ("3,234", 1.0),
        ("32億3,400万円", 1.0),
        ("32.34億円", 1.0),
        ("約32億円の増加", 0.0),  # 1.05% off
        ("3,234,000千円", 1.0),
        ("3,234,000,000円", 1.0),
        ("0.003234兆円", 1.0),
        ("3,234 百万円。", 1.0),
        ("3,234%", 0.0),
        ("3,234パーセント", 0.0),
        ("3,234ポイント", 0.0),
        ("3,234ドル", 0.0),
        ("3,234円", 0.0),
        ("3,234千円", 0.0),
        ("3,234億円", 0.0),
        ("-3,234百万円", 0.0),
        ("3,234百万円%", 0.0),  # two units
    ],
)
def test_amounts_compare_units(gold, reply, expected):
    assert _score(gold, reply) == expected


@pytest.mark.parametrize(
    "gold, reply, expected",
    [
        ("-32,340百万円", "△323億4,000万円", 1.0),
        ("1,509,673", "1兆5,096億7,300万円", 1.0),
        ("5.2%", "5.2%", 1.0),
        ("5.2%", "5.2", 1.0),
        ("5.2%", "5.2パーセント", 1.0),
        ("5.2%", "5.2百万円", 0.0),
        ("-3.6ポイント", "-3.6%", 1.0),
        ("-3.6ポイント", "-360bps", 1.0),
        ("-3.6ポイント", "-3.6bps", 0.0),
        ("0百万円", "0円", 1.0),
        ("0百万円", "1円", 0.0),
        ("増収", "増収", 1.0),
        ("増収", "減収", 0.0),
    ],
)
def test_other_answers_compare_units(gold, reply, expected):
    assert _score(gold, reply) == expected


@pytest.mark.parametrize(
    "sign", ["-", "- ", "\u2212", "\u2212 ", "\uff0d", "\uff0d ", "△", "△ ", "▲ "]
)
@pytest.mark.parametrize(
    "gold, amount, expected",
    [
        ("-3.6%", "3.6%", 1.0),
        ("-3.6%", "360bps", 1.0),
        ("-3.6%", "3.6百万円", 0.0),
        ("3.6%", "3.6%", 0.0),
        ("3.6%", "360bps", 0.0),
        ("-3,234", "32億3,400万円", 1.0),
    ],
)
def test_minus_signs_are_read_the_same(sign, gold, amount, expected):
    assert _score(gold, sign + amount) == expected


def test_minus_sign_after_text():
    assert _score("-3.6%", "約\u2212360bps") == 1.0
    assert _score("3.6%", "約\u2212360bps") == 0.0
