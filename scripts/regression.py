"""Compare evaluation results on the working tree and optional trusted Git revisions.

Run from the repository root, e.g. python -m scripts.regression --models gpt2
--tasks boolq,wikitext --limit 10 --branches main. Each revision must support
the current lm_eval CLI and share the active Python environment.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


seq2seq_models = ["google/flan-t5-small"]
causal_models = [
    "gpt2",
    "facebook/opt-125m",
    "EleutherAI/gpt-neo-125m",
    "EleutherAI/pythia-160m",
]
model_names = seq2seq_models + causal_models


completion_tasks = ["boolq", "lambada_openai", "winogrande"]
choice_tasks = ["hellaswag", "openbookqa", "piqa"]
perplexity_tasks = ["wikitext"]
generation_tasks = []
task_names = completion_tasks + choice_tasks + perplexity_tasks + generation_tasks


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branches", type=lambda s: s.split(","), default=[])
    parser.add_argument("--models", type=lambda s: s.split(","), default=model_names)
    parser.add_argument("--tasks", type=lambda s: s.split(","), default=task_names)
    parser.add_argument(
        "--acc_norm",
        nargs="?",
        const="true",
        default="false",
        type=str.lower,
        choices=["true", "false", "1", "0"],
    )
    parser.add_argument("--perplexity", default="word_perplexity")
    parser.add_argument("--num_fewshot", type=int, default=0)
    parser.add_argument("--limit", type=float, default=None)
    parser.add_argument("--model", default="hf")
    parser.add_argument("--model_args", default="")
    parser.add_argument("--batch_size", default="auto")
    args = parser.parse_args()
    args.acc_norm = args.acc_norm in ("true", "1")

    # Expand patterns once so every revision evaluates the same set of tasks.
    if args.tasks == ["all_tasks"] or any(
        char in task for task in args.tasks for char in "*?["
    ):
        from lm_eval.tasks import TaskManager

        manager = TaskManager()
        if args.tasks == ["all_tasks"]:
            args.tasks = manager.all_subtasks
        else:
            matches = []
            for pattern in args.tasks:
                tasks = manager.match_tasks([pattern])
                if not tasks:
                    parser.error(f"No tasks match {pattern!r}")
                matches.extend(tasks)
            args.tasks = list(dict.fromkeys(matches))
    return args


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()  # noqa: S603, S607


@contextmanager
def revision_tree(branch):
    """Run a comparison without switching or modifying the caller's checkout."""
    commit = git("rev-parse", "--verify", "--end-of-options", f"{branch}^{{commit}}")
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "checkout"
        git("worktree", "add", "--detach", tree, commit)
        try:
            yield tree
        finally:
            git("worktree", "remove", tree)


def eval_models(args, branch, cwd):
    start_time = time.perf_counter()
    results = {}
    output_root = Path("data/regression").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        tasks = args.tasks
        batch_size = args.batch_size
        if model in seq2seq_models:
            tasks = [task for task in tasks if task not in perplexity_tasks]
            if not tasks:
                continue
            if batch_size == "auto":
                batch_size = "64"

        # EvaluationTracker adds a timestamp to .json paths. Never pick up
        # another model's results or a stale file from a previous run.
        output_dir = Path(tempfile.mkdtemp(dir=output_root))
        # Expanded task lists can exceed the OS command-line length limit.
        config = output_dir / "tasks.json"
        config.write_text(json.dumps({"tasks": tasks}), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "lm_eval",
            "run",
            "--model",
            args.model,
            "--config",
            str(config),
            "--num_fewshot",
            str(args.num_fewshot),
            "--batch_size",
            batch_size,
            "--output_path",
            str(output_dir / "results.json"),
        ]
        if args.model_args:
            command.extend(["--model_args", args.model_args])
        # The model in the report header must take precedence over shared defaults.
        command.extend(["--model_args", json.dumps({"pretrained": model})])
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])

        print(f"Evaluating {model} on {len(tasks)} tasks at {branch} in {output_dir}")
        subprocess.run(command, cwd=cwd, check=True)  # noqa: S603
        files = list(output_dir.glob("results_*.json"))
        if len(files) != 1:
            raise RuntimeError(
                f"Expected one results file in {output_dir}, found {len(files)}"
            )
        results[model] = json.loads(files[0].read_text(encoding="utf-8"))["results"]

    return results, time.perf_counter() - start_time


def extract_value(args, results, model, task):
    """Return the metric, its displayed value and optional standard error."""
    row = results.get(model, {}).get(task, {})
    metrics = ["acc_norm", "acc"] if args.acc_norm else ["acc"]
    for metric in [*metrics, args.perplexity]:
        value = row.get(f"{metric},none")
        if isinstance(value, (int, float)):
            scale = 100 if metric in metrics else 1
            error = row.get(f"{metric}_stderr,none")
            stderr = error * scale if isinstance(error, (int, float)) else None
            return metric, value * scale, stderr
    return None


def format_value(args, results, model, task):
    measurement = extract_value(args, results, model, task)
    if measurement is None:
        return "N/A"
    _, value, error = measurement
    return f"{value:.2f}" if error is None else f"{value:.2f} ± {error:.2f}"


def format_diff(args, results1, results2, model, task):
    first = extract_value(args, results1, model, task)
    second = extract_value(args, results2, model, task)
    if first is None or second is None or first[0] != second[0]:
        return "N/A"
    diff = second[1] - first[1]
    return f"**+{diff:.2f}**" if diff > 0 else f"{diff:.2f}"


def main():
    args = parse_args()
    initial_branch = git("branch", "--show-current") or "HEAD"

    results, runtime = eval_models(args, initial_branch, Path.cwd())
    runs = []
    for branch in args.branches:
        with revision_tree(branch) as tree:
            runs.append((branch, *eval_models(args, branch, tree)))

    def row(label, values):
        print(f"|{label}|{'|'.join(values)}|")

    print()
    row("task", args.models)
    row("--", ["--"] * len(args.models))
    for task in args.tasks:
        row(
            f"{task} ({initial_branch})",
            (format_value(args, results, model, task) for model in args.models),
        )
        for branch, branch_results, _ in runs:
            row(
                f"{task} ({branch})",
                (
                    format_value(args, branch_results, model, task)
                    for model in args.models
                ),
            )
            row(
                f"{task} (diff)",
                (
                    format_diff(args, results, branch_results, model, task)
                    for model in args.models
                ),
            )

    print()
    print("|branch|runtime|%|")
    print("|--|--|--|")
    print(f"|{initial_branch}|{runtime:.1f}s|100%|")
    for branch, _, branch_runtime in runs:
        print(f"|{branch}|{branch_runtime:.1f}s|{100 * branch_runtime / runtime:.2f}%|")


if __name__ == "__main__":
    main()
