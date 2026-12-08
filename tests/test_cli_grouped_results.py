"""Offline regression coverage for the CLI results tables."""

import json
import os
import re
import subprocess
import sys

import yaml


def test_cli_prints_group_and_subtask_scores(tmp_path):
    # Unequal sizes distinguish a sample-weighted mean (0.25) from a
    # simple mean of the task scores (0.5). DummyLM always emits "lol".
    tasks = []
    for name, target, sample_count in (("Match", "lol", 1), ("Mismatch", "other", 3)):
        dataset_path = tmp_path / f"{name.lower()}.json"
        dataset_path.write_text(
            json.dumps(
                [
                    {"question": f"Example {i}?", "answer": target}
                    for i in range(sample_count)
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
            "HF_DATASETS_CACHE": str(tmp_path / "hf" / "datasets"),
            "PYTHONIOENCODING": "utf-8",
        },
        capture_output=True,
        encoding="utf-8",
        check=False,
        timeout=90,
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
    task_header, group, match, mismatch, group_header, group_summary = rows
    assert task_header == ["Tasks", *columns]
    assert group_header == ["Groups", *columns]
    assert [row[0] for row in (group, match, mismatch)] == [
        "Regression Group",
        "- Match",
        "- Mismatch",
    ]
    assert group_summary == group
    for row, expected_score in zip(
        (group, match, mismatch), (0.25, 1.0, 0.0), strict=True
    ):
        assert row[2:6] == ["none", "0", "exact_match", "↑"]
        assert float(row[6]) == expected_score
    # One sample has no estimate of stderr; three identical scores have zero.
    assert match[7:] == ["±", "N/A"]
    assert mismatch[7] == "±"
    assert float(mismatch[8]) == 0.0
