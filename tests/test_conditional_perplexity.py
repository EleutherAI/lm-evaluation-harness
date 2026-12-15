import math

import datasets
import pytest

from lm_eval.api.task import ConfigurableTask


def test_conditional_perplexity_uses_target_lengths():
    docs = [
        {"prompt": "A long prompt with several words", "answer": " été\t"},
        {"prompt": "Q", "answer": "two words"},
    ]
    metrics = [
        "acc",
        "perplexity",
        "word_perplexity",
        "byte_perplexity",
        "bits_per_byte",
    ]
    task = ConfigurableTask(
        config={
            "task": "conditional_perplexity",
            "custom_dataset": lambda **kwargs: datasets.DatasetDict(
                {"test": datasets.Dataset.from_list(docs)}
            ),
            "test_split": "test",
            "doc_to_text": "prompt",
            "doc_to_target": "answer",
            "output_type": "loglikelihood",
            "metric_list": [{"metric": metric} for metric in metrics],
        }
    )
    samples = [
        task.process_results(docs[0], [(-math.log(2), True)]),
        task.process_results(docs[1], [(-math.log(8), False)]),
    ]
    aggregates = {
        name: task.aggregation()[name]([sample[name] for sample in samples])
        for name in metrics
    }
    # Joint probability is 1/16 across two answers, three words and 16 UTF-8 bytes.
    assert aggregates == pytest.approx(
        {
            "acc": 0.5,
            "perplexity": 4,
            "word_perplexity": 16 ** (1 / 3),
            "byte_perplexity": 16 ** (1 / 16),
            "bits_per_byte": 4 / 16,
        }
    )
    blank = task.process_results({"prompt": "Q", "answer": " \t"}, [(-1, False)])
    assert blank["word_perplexity"] == (-1, 0)
    assert blank["byte_perplexity"] == (-1, 2)
