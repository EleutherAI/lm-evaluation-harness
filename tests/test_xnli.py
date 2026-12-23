from pathlib import Path

import pytest
import yaml

from lm_eval.tasks.xnli.utils import LANGUAGES, gen_lang_yamls
from lm_eval.utils import apply_template


XNLI_DIR = Path(__file__).parents[1] / "lm_eval" / "tasks" / "xnli"


def load_config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_arabic_choices_use_the_word_for_no():
    config = load_config(XNLI_DIR / "xnli_ar.yaml")

    choices = apply_template(
        config["doc_to_choice"], {"premise": "PREMISE", "hypothesis": "HYPOTHESIS"}
    )

    assert "PREMISE, صحيح? نعم, HYPOTHESIS" in choices
    assert "PREMISE, صحيح? لا, HYPOTHESIS" in choices
    assert "رقم" not in choices


@pytest.fixture(scope="module")
def generated_dir(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("xnli")
    gen_lang_yamls(output_dir=str(output_dir), overwrite=False)
    return output_dir


@pytest.mark.parametrize("lang", LANGUAGES)
def test_checked_in_configs_match_generator(lang, generated_dir):
    name = f"xnli_{lang}.yaml"
    assert load_config(XNLI_DIR / name) == load_config(generated_dir / name)
