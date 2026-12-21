import glob
import os

import yaml


INCLUDE_DIR = os.path.join(
    os.path.dirname(__file__), "..", "lm_eval", "tasks", "include"
)


def test_include_prompts_have_no_indented_option_lines():
    # A YAML line break inside the quoted doc_to_text used to add a leading space
    # to the "D." line only. Every option line should start at column 0.
    paths = glob.glob(
        os.path.join(INCLUDE_DIR, "**", "_*template_yaml"), recursive=True
    )
    assert paths, "no INCLUDE templates found"
    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = yaml.safe_load(f)["doc_to_text"]
        lines = text.split("\n")
        assert lines[-1] == "Answer:", path
        for line in lines[-5:-1]:
            assert line == line.lstrip(), f"{path}: indented line {line!r}"
        assert [line[:2] for line in lines[-5:-1]] == ["A.", "B.", "C.", "D."], path
