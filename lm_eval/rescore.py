"""Score saved text generation samples without a model backend."""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lm_eval.api.instance import Instance
from lm_eval.evaluator_utils import _process_results, get_sample_size
from lm_eval.tasks import TaskManager
from lm_eval.utils import handle_non_serializable, hash_string


if TYPE_CHECKING:
    from lm_eval.result_schema import EvalResults


def _doc_hash(doc: dict) -> str:
    return hash_string(
        json.dumps(doc, indent=2, default=handle_non_serializable, ensure_ascii=False)
    )


def _read_samples(path: Path, task_name: str, docs: dict[int, dict]) -> list[Instance]:
    # Each filter writes a row, but the underlying responses must be identical.
    instances: dict[int, Instance] = {}
    filters: dict[int, set[str]] = defaultdict(set)
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            location = f"{path}:{line_number}"
            try:
                record: dict[str, Any] = json.loads(line)
                doc_id = record["doc_id"]
                saved_doc = record["doc"]
                arguments = record["arguments"]
                responses = record["resps"]
                filter_name = record["filter"]
                if not isinstance(filter_name, str):
                    raise TypeError("filter must be a string")
            except (ValueError, KeyError, TypeError) as err:
                raise ValueError(f"{location}: invalid sample record") from err

            if type(doc_id) is not int or doc_id not in docs:
                raise ValueError(f"{location}: unexpected doc_id {doc_id!r}")
            doc = docs[doc_id]
            if saved_doc != json.loads(
                json.dumps(doc, default=handle_non_serializable, ensure_ascii=False)
            ) or record.get("doc_hash") != _doc_hash(doc):
                raise ValueError(
                    f"{location}: dataset document does not match doc_id {doc_id}"
                )
            if filter_name in filters[doc_id]:
                raise ValueError(
                    f"{location}: duplicate doc_id {doc_id} for filter {filter_name!r}"
                )
            filters[doc_id].add(filter_name)

            if not isinstance(arguments, dict) or set(arguments) != {"gen_args_0"}:
                raise ValueError(f"{location}: expected one text generation request")
            request = arguments["gen_args_0"]
            if (
                not isinstance(request, dict)
                or set(request) != {"arg_0", "arg_1"}
                or not isinstance(request["arg_0"], str)
                or not isinstance(request["arg_1"], dict)
                or record.get("prompt_hash") != hash_string(request["arg_0"])
                or not isinstance(responses, list)
                or len(responses) != 1
                or not isinstance(responses[0], list)
                or not responses[0]
                or not all(isinstance(response, str) for response in responses[0])
            ):
                raise ValueError(
                    f"{location}: expected logged text generation arguments and responses"
                )

            instance = Instance(
                request_type="generate_until",
                doc=doc,
                arguments=(request["arg_0"], request["arg_1"]),
                idx=0,
                metadata=(task_name, doc_id, len(responses[0])),
                resps=responses[0],
            )
            previous = instances.setdefault(doc_id, instance)
            if (
                previous.arguments != instance.arguments
                or previous.resps != instance.resps
            ):
                raise ValueError(
                    f"{location}: conflicting responses for doc_id {doc_id}"
                )

    filter_names = next(iter(filters.values()), set())
    for doc_id in docs:
        if doc_id not in instances:
            raise ValueError(f"{path}: missing doc_id {doc_id}")
        if filters[doc_id] != filter_names:
            raise ValueError(f"{path}: inconsistent filter rows for doc_id {doc_id}")
    return [instances[doc_id] for doc_id in docs]


def rescore(
    task_name: str,
    samples_path: Path,
    *,
    task_manager: TaskManager | None = None,
    limit: float | None = None,
) -> "EvalResults":
    """Apply the current task's filters and metrics to its saved generations."""
    # Sample records have no task identifier. Require the tracker filename to
    # distinguish tasks that use the same documents with different prompts.
    prefix, separator, date = samples_path.stem.rpartition("_")
    if (
        samples_path.suffix != ".jsonl"
        or not separator
        or prefix != f"samples_{task_name}"
        or not date
    ):
        raise ValueError(
            f"Expected the original samples_{task_name}_<timestamp>.jsonl filename"
        )

    manager = TaskManager() if task_manager is None else task_manager
    loaded = manager.load([task_name])
    if set(loaded["tasks"]) != {task_name} or loaded["groups"]:
        raise ValueError("Rescoring requires exactly one task, not a group or tag")
    task = loaded["tasks"][task_name]
    if (
        task.get_config("output_type") != "generate_until"
        or getattr(task, "MULTIMODAL", False)
        or getattr(task, "UNSAFE_CODE", False)
    ):
        raise ValueError(
            "Rescoring requires a text generate_until task not marked as unsafe"
        )

    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("Document limit must be positive and finite")
    docs = dict(task.doc_iterator(limit=get_sample_size(task, limit)))
    if not docs:
        raise ValueError(f"Task {task_name!r} has no documents to rescore")
    task._instances = _read_samples(samples_path, task_name, docs)
    task.apply_filters()
    raw_metrics = defaultdict(list)
    for instance in task.instances:
        for filter_name, response in instance.filtered_resps.items():
            for metric, value in task.process_results(instance.doc, [response]).items():
                raw_metrics[(metric, filter_name)].append(value)
    return _process_results(
        {task_name: {"task": task, "raw_metrics": raw_metrics, "logged_samples": []}},
        bootstrap_iters=0,
    )._to_eval_results()
