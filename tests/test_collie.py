import pytest


@pytest.fixture
def collie(monkeypatch):
    pytest.importorskip("nltk", minversion="3.9.1")
    # Skip the rank-zero resource download when importing the task.
    monkeypatch.setenv("LOCAL_RANK", "1")
    from lm_eval.tasks.collie import constraints, utils

    return constraints, utils


@pytest.mark.parametrize(
    ("constraint_id", "tokenizer", "targets"),
    [
        ("c07", "word_tokenize", '["red", "blue"]'),
        ("c08", "sent_tokenize", '"red"'),
    ],
)
def test_collie_missing_tokenizer_data(
    collie, monkeypatch, constraint_id, tokenizer, targets
):
    constraints, utils = collie

    def missing_resource(text):
        raise LookupError("Resource punkt_tab not found")

    monkeypatch.setattr(constraints, tokenizer, missing_resource)
    doc = {"constraint_id": constraint_id, "targets": targets}
    with pytest.raises(LookupError, match="punkt_tab"):
        utils.process_results(doc, ["red and blue"])


def test_collie_word_constraint_scores(collie, monkeypatch):
    constraints, utils = collie
    monkeypatch.setattr(constraints, "word_tokenize", str.split)
    doc = {"constraint_id": "c07", "targets": '["red", "blue"]'}
    assert utils.process_results(doc, ["red and blue"]) == {"acc": True}
    assert utils.process_results(doc, ["red and green"]) == {"acc": False}
