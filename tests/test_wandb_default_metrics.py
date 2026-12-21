from unittest.mock import Mock

import pytest

from lm_eval.loggers.wandb_logger import WandbLogger


@pytest.mark.parametrize(
    "metric_config",
    [{}, {"metric_list": None}, {"metric_list": [{"metric": "exact_match"}]}],
    ids=["omitted", "null", "explicit"],
)
def test_log_sample_tables_with_default_metrics(metric_config):
    task_name = "answer_probe"
    logger = WandbLogger.__new__(WandbLogger)
    logger.run = Mock()
    logger.step = None
    logger._log_samples_as_artifact = Mock()
    logger.post_init(
        {
            "results": {task_name: {"exact_match,none": 1.0}},
            "configs": {task_name: {"output_type": "generate_until", **metric_config}},
        }
    )
    logger._get_config()

    samples = [
        {
            "doc_id": 0,
            "target": "yes",
            "arguments": [("Reply with yes.", {})],
            "resps": [["yes"]],
            "filtered_resps": ["yes"],
            "metrics": ["exact_match"],
            "exact_match": 1.0,
        }
    ]

    logger.log_eval_samples({task_name: samples})

    (payload,) = logger.run.log.call_args.args
    table = payload[f"{task_name}_eval_results"]
    assert table["exact_match"].tolist() == [1.0]
    assert table["raw_predictions"].tolist() == ["yes"]
    logger._log_samples_as_artifact.assert_called_once_with(samples, task_name)


def test_default_rolling_metrics_keep_counts_for_each_sample():
    logger = WandbLogger.__new__(WandbLogger)
    samples = [
        {
            "doc_id": 0,
            "target": "one word",
            "arguments": [("one word",)],
            "resps": [[-2.0]],
            "filtered_resps": [-2.0],
            "metrics": ["word_perplexity"],
            "word_perplexity": (-2.0, 2),
        },
        {
            "doc_id": 1,
            "target": "another word",
            "arguments": [("another word",)],
            "resps": [[-3.0]],
            "filtered_resps": [-3.0],
            "metrics": ["byte_perplexity"],
            "byte_perplexity": (-3.0, 12),
        },
    ]

    table = logger._generate_dataset(samples, {"output_type": "loglikelihood_rolling"})

    assert table.loc[0, "word_perplexity_loglikelihood"] == -2.0
    assert table.loc[0, "word_perplexity_words"] == 2
    assert table.loc[1, "byte_perplexity_loglikelihood"] == -3.0
    assert table.loc[1, "byte_perplexity_bytes"] == 12
    assert table["word_perplexity_words"].isna().tolist() == [False, True]
    assert table["byte_perplexity_bytes"].isna().tolist() == [True, False]
