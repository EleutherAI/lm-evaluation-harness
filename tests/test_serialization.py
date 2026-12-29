import json

import numpy as np
import pytest

from lm_eval.loggers.utils import _handle_non_serializable
from lm_eval.utils import handle_non_serializable


def test_handle_non_serializable_numpy_scalars():
    """All numpy scalar types must serialize to JSON numbers/booleans, not quoted strings.

    Regression: only np.int64/np.int32 were special-cased, so np.float32/float16,
    np.int16/int8/uint8 and np.bool_ fell through to str(o) and were written to the
    results/samples JSON as quoted strings (e.g. "0.5", "True", "5").
    """
    for handler in (handle_non_serializable, _handle_non_serializable):
        # numpy floats -> JSON numbers
        for f in (np.float16(0.5), np.float32(0.5), np.float64(0.5)):
            val = json.loads(json.dumps(f, default=handler))
            assert val == 0.5 and isinstance(val, float)

        # numpy booleans -> JSON booleans
        assert json.loads(json.dumps(np.bool_(True), default=handler)) is True
        assert json.loads(json.dumps(np.bool_(False), default=handler)) is False

        # numpy integers of every width -> JSON ints
        for i in (np.int8(5), np.int16(5), np.int32(5), np.int64(5), np.uint8(5)):
            val = json.loads(json.dumps(i, default=handler))
            assert val == 5 and isinstance(val, int)

        # sets still convert to lists
        assert json.loads(json.dumps({1, 2}, default=handler)) == [1, 2]


@pytest.mark.parametrize("predict_only", [False, True], ids=["scored", "predict-only"])
def test_logged_samples_keep_all_repeats_with_default_filter(tmp_path, predict_only):
    from datasets import Dataset

    from lm_eval import evaluator
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.loggers.evaluation_tracker import EvaluationTracker
    from lm_eval.models.dummy import DummyLM
    from lm_eval.tasks import TaskManager

    answers = iter(["4", "5", "5"])

    class AdditionLM(DummyLM):
        tokenizer = None  # Avoid loading a tokenizer for metadata in simple_evaluate.

        def generate_until(self, requests, disable_tqdm=False):
            return [next(answers) for _ in requests]

    data = Dataset.from_dict({"question": ["What is 2 + 3?"], "answer": ["5"]})
    task = ConfigurableTask(
        config={
            "task": "addition",
            "custom_dataset": lambda: {"test": data},
            "test_split": "test",
            "output_type": "generate_until",
            "doc_to_text": "question",
            "doc_to_target": "answer",
            "repeats": 3,
        }
    )

    results = evaluator.simple_evaluate(
        model=AdditionLM(),
        tasks=[task],
        task_manager=TaskManager(include_defaults=False),
        log_samples=not predict_only,
        predict_only=predict_only,
        bootstrap_iters=0,
        random_seed=None,
        numpy_random_seed=None,
        torch_random_seed=None,
    )
    assert results is not None

    tracker = EvaluationTracker(output_path=str(tmp_path))
    samples = results.pop("samples")
    tracker.save_results_aggregated(results, samples)
    tracker.save_results_samples("addition", samples["addition"])
    (path,) = tmp_path.rglob("samples_*.jsonl")
    sample = json.loads(path.read_text(encoding="utf-8"))
    assert sample["resps"] == [["4", "5", "5"]]
    assert sample["filter"] == "none"
    assert sample["filtered_resps"] == ["4"]
    if predict_only:
        assert sample["metrics"] == ["bypass"]
        assert "exact_match" not in sample
    else:
        assert sample["exact_match"] == 0
