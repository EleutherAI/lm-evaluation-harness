from unittest.mock import Mock

import pytest

from lm_eval.tasks.pisa import utils


@pytest.mark.parametrize(
    ("response", "answer"),
    [
        ("A. is too small. B. is correct", "B"),
        ("B. is too small. A. is correct", "A"),
        ("A. red B. blue C. green B. final", "B"),
        ("I considered A but chose B. because it fits", "B"),
        ("A\nB\n", "B"),
        ("(A) or (C) rather than B", "C"),
        ("B.", "B"),
        ("**B.**", "B"),
        ("B., because it fits", "B"),
        ("The answer is `B.`", "B"),
        ("(Z) then B.   ", "B"),
        ("First red seemed likely but ultimately BLUE wins", "B"),
        ("The image shows a solid green square", "C"),
    ],
)
def test_pisa_scores_the_last_matching_option(response, answer, monkeypatch):
    def unexpected_guess(choices):
        pytest.fail(f"Fell back to a random guess for {response!r}")

    monkeypatch.setattr(utils.random, "choice", unexpected_guess)
    doc = {"choices": "['red', 'blue', 'green']", "answer": "ABC".index(answer)}
    assert utils.pisa_process_results(doc, [response]) == {"acc": 1.0}
    doc["answer"] = (doc["answer"] + 1) % 3
    assert utils.pisa_process_results(doc, [response]) == {"acc": 0.0}


@pytest.mark.parametrize("response", ["USA vs BBC", "USA. BBC.", "B.B.C.", "", "Z"])
def test_pisa_falls_back_when_no_label_matches(response, monkeypatch):
    guess = Mock(return_value="C")
    monkeypatch.setattr(utils.random, "choice", guess)
    doc = {"choices": "['red', 'blue', 'green']", "answer": 2}
    assert utils.pisa_process_results(doc, [response]) == {"acc": 1.0}
    guess.assert_called_once_with(["A", "B", "C"])
