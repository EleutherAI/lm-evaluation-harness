"""Tasks that differ only in their `prompt_N` folder must use different prompts.

A prompt-variant suite reports one score per prompt. When two variants resolve
to the same prompt the suite still runs, and one score is reported twice under
two names: `mafand_*_prompt_3` (African language to English/French) pointed at
the function for prompt 2.
"""

import ast
import re
from collections import defaultdict
from pathlib import Path

import yaml


TASKS_DIR = Path(__file__).parent.parent / "lm_eval" / "tasks"
PROMPT_KEYS = ("description", "doc_to_text", "doc_to_choice", "doc_to_target")


def _function_body(folder: Path, reference: str) -> str:
    """Source of a `!function module.name`, without the name, or the reference."""
    module, _, name = reference.rpartition(".")
    path = folder / f"{module}.py"
    if path.exists():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return "\n".join(map(ast.unparse, [node.args, *node.body]))
    return f"{folder}:{reference}"


def _load(path: Path) -> dict:
    """Config with `include` merged and each `!function` replaced by its source."""

    # Read as text, so no task module or optional dependency is imported.
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor(
        "!function",
        lambda _, node: _function_body(path.parent, node.value),
    )
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)  # noqa: S506
    if not isinstance(config, dict):
        return {}
    include = config.pop("include", None)
    if isinstance(include, str) and (path.parent / include).exists():
        config = {**_load(path.parent / include), **config}
    return config


def test_prompt_variants_use_different_prompts():
    variants = defaultdict(lambda: defaultdict(list))
    for path in sorted(TASKS_DIR.rglob("prompt_*/**/*.yaml")):
        config = _load(path)
        task = config.get("task")
        if not isinstance(task, str):
            continue
        family = re.sub(r"prompt_\d+", "prompt_N", str(path.parent))
        name = re.sub(r"prompt_\d+", "prompt_N", task)
        prompt = tuple(str(config.get(key)) for key in PROMPT_KEYS)
        variants[family, name][prompt].append(task)

    assert variants, "no prompt variants found"
    repeated = [
        tasks
        for prompts in variants.values()
        for tasks in prompts.values()
        if len(tasks) > 1
    ]
    assert not repeated, "tasks share one prompt under different names:\n" + "\n".join(
        f"  {', '.join(tasks)}" for tasks in repeated
    )
