from unittest.mock import Mock

import pytest

from lm_eval.config.task import TaskConfig
from lm_eval.loggers.wandb_logger import WandbLogger


@pytest.mark.parametrize("metric_list", [None, [{"metric": "acc"}]])
def test_log_eval_samples_with_default_metrics(metric_list, monkeypatch):
    config = TaskConfig(
        task="example", output_type="multiple_choice", metric_list=metric_list
    ).to_dict()
    samples = {
        "example": [
            {
                "doc_id": 7,
                "target": 1,
                "arguments": [("question", "A"), ("question", "B")],
                "resps": [[(-2.0, False)], [(-1.0, True)]],
                "filtered_resps": [(-2.0, False), (-1.0, True)],
                "metrics": ["acc", "acc_norm"] if metric_list is None else ["acc"],
                "acc": 1.0,
                **({"acc_norm": 0.5} if metric_list is None else {}),
            },
        ]
    }
    logger = WandbLogger.__new__(WandbLogger)
    logger.run = Mock()
    logger.step = 3
    log_artifact = Mock()
    monkeypatch.setattr(logger, "_log_samples_as_artifact", log_artifact)
    logger.post_init(
        {"results": {"example": {"acc,none": 1.0}}, "configs": {"example": config}}
    )
    logger._get_config()

    logger.log_eval_samples(samples)

    args, kwargs = logger.run.log.call_args
    assert kwargs == {"step": 3}
    table = args[0]["example_eval_results"]
    assert table["id"].tolist() == [7]
    assert table["acc"].tolist() == [1.0]
    if metric_list is None:
        assert table["acc_norm"].tolist() == [0.5]
    else:
        assert "acc_norm" not in table
    log_artifact.assert_called_once_with(samples["example"], "example")
