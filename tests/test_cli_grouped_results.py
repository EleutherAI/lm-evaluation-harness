"""Offline regression coverage for the CLI results tables."""

import json
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest
import yaml


@pytest.fixture
def datasets_cache():
    # Datasets embeds the cache path in the lock filename. Using pytest's
    # nested tmp_path can exceed the Windows path length limit.
    with TemporaryDirectory() as cache:
        yield cache


def test_cli_prints_group_and_subtask_scores(tmp_path, datasets_cache):
    # DummyLM always emits "lol", so the task scores are 1 and 2/3.
    # Unequal sizes give a sample-weighted score of 3/4 and a simple mean of 5/6.
    tasks = []
    for name, answers in (("Match", ("lol",)), ("Mixed", ("lol", "lol", "other"))):
        dataset_path = tmp_path / f"{name.lower()}.json"
        dataset_path.write_text(
            json.dumps(
                [
                    {"question": f"Example {i}?", "answer": answer}
                    for i, answer in enumerate(answers)
                ]
            ),
            encoding="utf-8",
        )
        tasks.append(
            {
                "task": f"fixture_{name.lower()}",
                "task_alias": name,
                "dataset_path": "json",
                "dataset_kwargs": {"data_files": {"test": str(dataset_path)}},
                "test_split": "test",
                "output_type": "generate_until",
                "doc_to_text": "question",
                "doc_to_target": "answer",
                "num_fewshot": 0,
                "metric_list": [
                    {
                        "metric": "exact_match",
                        "aggregation": "mean",
                        "higher_is_better": True,
                    }
                ],
            }
        )
    (tmp_path / "group.yaml").write_text(
        yaml.safe_dump(
            {
                "group": "regression_group",
                "group_alias": "Regression Group",
                "task": tasks,
                "aggregate_metric_list": [
                    {
                        "metric": "exact_match",
                        "aggregation": "mean",
                        "weight_by_size": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    run = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "lm_eval",
            "run",
            "--model",
            "dummy",
            "--tasks",
            "regression_group",
            "--include_path",
            str(tmp_path),
        ],
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HOME": str(tmp_path / "hf"),
            "HF_DATASETS_CACHE": datasets_cache,
            "PYTHONIOENCODING": "utf-8",
        },
        capture_output=True,
        encoding="utf-8",
        check=False,
        # Discovering the built-in YAML tasks can take minutes on Windows.
        timeout=600 if sys.platform == "win32" else 90,
    )
    assert run.returncode == 0, run.stdout + run.stderr

    # Ignore renderer padding and Markdown separator rows, not row order.
    rows = [
        [cell.strip() for cell in line[1:-1].split("|")]
        for line in run.stdout.splitlines()
        if line.startswith("|") and not re.fullmatch(r"[\s|:-]+", line)
    ]
    columns = ["Version", "Filter", "n-shot", "Metric", "", "Value", "", "Stderr"]
    assert len(rows) == 6, run.stdout
    task_header, group, single, mixed, group_header, group_summary = rows
    assert task_header == ["Tasks", *columns]
    assert group_header == ["Groups", *columns]
    assert all(len(row) == len(task_header) for row in rows), run.stdout
    assert [row[0] for row in (group, single, mixed)] == [
        "Regression Group",
        "- Match",
        "- Mixed",
    ]
    # The two tables can render the same score with different trailing zeros.
    assert group_summary[:6] == group[:6]
    assert float(group_summary[6]) == float(group[6])
    assert group_summary[7:] == group[7:]

    # The CLI rounds scores and standard errors to four decimal places.
    for row, expected_score in ((group, 3 / 4), (single, 1.0), (mixed, 2 / 3)):
        assert row[2:6] == ["none", "0", "exact_match", "↑"]
        assert float(row[6]) == pytest.approx(expected_score, rel=0, abs=0.00005)
    assert single[7:] == ["±", "N/A"]
    assert group[7:] == ["±", "N/A"]
    assert mixed[7] == "±"
    assert float(mixed[8]) == pytest.approx(1 / 3, rel=0, abs=0.00005)
