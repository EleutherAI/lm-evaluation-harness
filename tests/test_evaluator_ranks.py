"""Single-process regression tests for distributed simple_evaluate dispatch."""

import os
from unittest.mock import Mock, patch

from lm_eval import evaluator
from lm_eval.api.model import LM, CachingLM


def _run_worker(*, rank, local_rank):
    model = Mock(spec=LM, rank=rank)
    manager = Mock(task_index={})
    task = Mock()
    task.get_config.side_effect = {"output_type": "loglikelihood", "num_fewshot": 0}.get
    manager.load.return_value = {"tasks": {"example": task}, "groups": {}}

    # Run the real cache wrapper, but never open a database or run inference.
    with (
        patch.dict(os.environ),
        patch("sqlitedict.SqliteDict") as database,
        patch.object(evaluator, "evaluate", return_value={"results": {}}) as evaluate,
        patch.object(evaluator, "get_git_commit_hash", return_value="test"),
        patch.object(evaluator, "add_env_info"),
        patch.object(evaluator, "add_tokenizer_info"),
    ):
        if local_rank is None:
            os.environ.pop("LOCAL_RANK", None)
        else:
            os.environ["LOCAL_RANK"] = str(local_rank)
        result = evaluator.simple_evaluate(
            model=model,
            tasks=["example"],
            task_manager=manager,
            use_cache="responses",
            random_seed=None,
            numpy_random_seed=None,
            torch_random_seed=None,
        )

    evaluate.assert_called_once()
    worker = evaluate.call_args.kwargs["lm"]
    assert isinstance(worker, CachingLM)
    assert worker.lm is model
    database.assert_called_once()
    return database.call_args.args[0], result


def test_single_process_returns_results_and_uses_rank_zero_cache():
    path, result = _run_worker(rank=0, local_rank=None)
    assert path == "responses_rank0.db"
    assert result is not None
    assert result["results"] == {}


def test_launcher_rank_zero_returns_results():
    path, result = _run_worker(rank=0, local_rank=0)
    assert path == "responses_rank0.db"
    assert result is not None
    assert result["results"] == {}


def test_tensor_parallel_worker_uses_local_rank_and_suppresses_results():
    # Tensor-parallel workers all report model rank zero.
    path, result = _run_worker(rank=0, local_rank=2)
    assert path == "responses_rank2.db"
    assert result is None


def test_nonzero_model_rank_takes_precedence_over_local_rank():
    path, result = _run_worker(rank=3, local_rank=1)
    assert path == "responses_rank3.db"
    assert result is None


def test_local_leader_with_nonzero_model_rank_suppresses_results():
    path, result = _run_worker(rank=3, local_rank=0)
    assert path == "responses_rank3.db"
    assert result is None
