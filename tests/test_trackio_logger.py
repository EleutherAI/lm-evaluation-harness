import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from lm_eval.loggers.trackio_logger import TrackioLogger


def test_log_eval_result_preserves_numpy_scores(monkeypatch):
    trackio = SimpleNamespace(init=Mock(), config={}, log=Mock())
    monkeypatch.setitem(sys.modules, "trackio", trackio)
    logger = TrackioLogger({"step": 12})
    logger.post_init(
        {
            "results": {
                "example": {
                    "alias": "Example",
                    "acc,none": np.float32(0.25),
                    "count,none": np.int64(3),
                    "valid,none": np.bool_(True),
                    "score,none": 0.5,
                }
            }
        }
    )

    logger.log_eval_result()

    trackio.log.assert_called_once()
    (metrics,), options = trackio.log.call_args
    assert options == {"step": 12}
    assert json.loads(json.dumps(metrics, allow_nan=False)) == {
        "example/acc": 0.25,
        "example/count": 3,
        "example/valid": True,
        "example/score": 0.5,
    }
