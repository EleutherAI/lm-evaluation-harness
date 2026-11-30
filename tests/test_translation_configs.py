"""Regression tests for the translation task YAML generator (#4659).

The generator used to write the group tags under ``group``, so ``TaskIndex``
classified every generated config as a group and then tried to use the list as
a dictionary key, silently skipping the file.
"""

import shutil
from pathlib import Path

import pytest
import yaml


TRANSLATION_DIR = (
    Path(__file__).resolve().parents[1] / "lm_eval" / "tasks" / "translation"
)


@pytest.fixture()
def generated(tmp_path):
    """Generate the translation configs into a temporary directory."""
    pytest.importorskip("pycountry")

    from lm_eval.tasks._index import TaskIndex
    from lm_eval.tasks.translation.utils import gen_lang_yamls

    shutil.copy(TRANSLATION_DIR / "wmt_common_yaml", tmp_path / "wmt_common_yaml")
    gen_lang_yamls(output_dir=str(tmp_path), overwrite=True)
    return tmp_path, TaskIndex


def test_generated_configs_are_indexable(generated):
    """Every generated config must be discoverable by the task index."""
    tmp_path, task_index = generated

    index = task_index.build([tmp_path])

    assert len(list(tmp_path.glob("*.yaml"))) == 8
    # Eight tasks; the tag values are additionally registered as group entries.
    assert {"wmt16-en-de", "wmt16-de-en", "iwslt2017-ar-en", "iwslt2017-en-ar"} <= set(
        index
    )
    assert "translation" in index
    assert "generate_until" in index


def test_generated_configs_use_tag_not_group(generated):
    """The generator must not emit a ``group`` key: a list there is unhashable."""
    tmp_path, _ = generated

    for path in tmp_path.glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text(encoding="utf8"))
        assert "group" not in cfg, f"{path.name} still writes a group list"
        assert isinstance(cfg["tag"], list)
