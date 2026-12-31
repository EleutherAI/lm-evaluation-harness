import shutil
import subprocess
import sys
from pathlib import Path

from lm_eval.tasks._yaml_loader import load_yaml


def test_generated_mmlu_prox_lite_tasks_use_lite_dataset(tmp_path):
    tasks = Path(__file__).resolve().parents[1] / "lm_eval" / "tasks"
    shutil.copytree(tasks / "mmlu_pro", tmp_path / "mmlu_pro")
    # Keep the full templates, but make the generator recreate the Lite tasks.
    output = shutil.copytree(
        tasks / "mmlu_prox",
        tmp_path / "mmlu_prox",
        ignore=shutil.ignore_patterns("*.yaml", "*_lite_template_yaml"),
    )
    generator = output / "mmlu_prox_lite_config_generator.py"
    subprocess.run(  # noqa: S603 - run the local generator with the test interpreter
        [sys.executable, generator], cwd=tmp_path, check=True, timeout=60
    )

    generated = list(output.glob("*/mmlu_prox_lite_*.yaml"))
    assert generated
    for path in generated:
        config = load_yaml(path, resolve_func=False)
        assert config["dataset_path"] == "li-lab/MMLU-ProX-Lite", path
        assert config["dataset_name"] == path.parent.name, path
