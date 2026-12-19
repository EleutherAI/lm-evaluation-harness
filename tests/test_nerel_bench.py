import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


def test_nerel_bench_scores_without_downloading_nltk_data(monkeypatch):
    nltk = pytest.importorskip("nltk")
    monkeypatch.setattr(nltk.data, "path", [])
    utils = Path(__file__).parents[1] / "lm_eval/tasks/nerel-bench/utils.py"

    with patch.object(nltk, "download") as download:
        metrics = runpy.run_path(str(utils))
        assert metrics["f1"](["Новосибирска!"], ["Новосибирск"]) == 1.0
        assert metrics["chrf"](["Новосибирска!"], ["Новосибирск"]) == 1.0
        download.assert_not_called()
