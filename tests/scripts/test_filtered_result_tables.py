import json
import runpy
from pathlib import Path

from lm_eval.utils import make_table
from scripts import make_table_results


def test_report_includes_filtered_task_and_group_tables(tmp_path, monkeypatch):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    monkeypatch.chdir(scripts)
    output = tmp_path / "results" / "model"
    output.mkdir(parents=True)
    results = {
        "results": {
            "qa": {
                "alias": "QA",
                "sample_len": 4,
                "exact_match,strict": 0.5,
                "exact_match_stderr,strict": 0.125,
                "exact_match,flexible": 0.75,
                "exact_match_stderr,flexible": "N/A",
            }
        },
        "groups": {"suite": {"exact_match,strict": 0.5}},
        "group_subtasks": {"suite": ["qa"]},
        "versions": {"qa": 1, "suite": 1},
    }
    (output / "results_run.json").write_text(json.dumps(results), encoding="utf-8")

    runpy.run_path(str(Path(make_table_results.__file__)), run_name="__main__")

    report = (output / "README.md").read_text(encoding="utf-8")
    assert make_table(results) in report
    assert make_table(results, "groups") in report


def test_filtered_metrics_without_alias_or_groups():
    results = {"versions": {"qa": 1}, "results": {"qa": {"acc,none": 0.5}}}
    assert make_table_results.make_table(results) == make_table(results)


def test_legacy_accuracy_still_uses_percentages():
    results = {"versions": {"qa": 1}, "results": {"qa": {"acc": 0.375}}}
    assert "37.5" in make_table_results.make_table(results)
