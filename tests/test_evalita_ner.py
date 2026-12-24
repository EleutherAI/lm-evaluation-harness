from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


EVALITA_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "evalita_llm"

DOC = {
    "text": "Mario Rossi lavora alla Fiat di Torino.",
    "entities": [
        {"entity_text": "Mario Rossi", "type": "PER"},
        {"entity_text": "Fiat", "type": "ORG"},
        {"entity_text": "Torino", "type": "LOC"},
    ],
}


@pytest.mark.parametrize(
    ("pattern", "separator"),
    [("_evalita-mp_ner-{}_group_{}.yaml", "%"), ("_evalita-mp_ner_{}_{}.yaml", ",")],
)
@pytest.mark.parametrize("dataset", ["adg", "fic", "wn"])
@pytest.mark.parametrize("prompt", ["p1", "p2"])
def test_answer_in_the_prompt_format_is_correct(pattern, separator, dataset, prompt):
    """The prompt, the few-shot target and the scorer must agree on the separator."""
    config = load_yaml(EVALITA_DIR / pattern.format(dataset, prompt))
    answer = separator.join(["Mario Rossi$PER", "Fiat$ORG", "Torino$LOC"])

    assert f"'{separator}'" in config["doc_to_text"]
    assert config["doc_to_target"](DOC) == answer
    predicted, gold = config["process_results"](DOC, [answer])["f1"]
    assert predicted == gold
