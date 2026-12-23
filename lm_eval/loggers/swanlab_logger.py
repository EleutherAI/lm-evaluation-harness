import copy
import logging
from typing import Any

from lm_eval.loggers.utils import remove_none_pattern


logger = logging.getLogger(__name__)


class SwanlabLogger:
    def __init__(self, init_args: dict[str, Any] | None = None) -> None:
        """Logs lm-evaluation-harness results to SwanLab.

        SwanLab (https://github.com/SwanHubX/SwanLab) is an open-source,
        lightweight experiment tracker for training and evaluation runs.

        Args:
            init_args: kwargs forwarded to ``swanlab.init``. Supports
                ``project``, ``name``, ``workspace``, ``group``, ``tags``,
                ``mode``, ``config``, and a ``step`` key consumed locally
                for the default log step.

        Usage from the CLI: ``--swanlab_args project=my-evals``.

        Programmatic usage::

            swanlab_logger.post_init(results)
            swanlab_logger.log_eval_result()
            swanlab_logger.log_eval_samples(samples)
        """
        try:
            import swanlab
        except ImportError as e:
            raise ImportError(
                "swanlab is not installed. Install it with `pip install swanlab` "
                "or `pip install lm_eval[swanlab]`."
            ) from e

        self._swanlab = swanlab
        self.swanlab_args: dict[str, Any] = dict(init_args or {})
        # pop the step key from the args to save for all logging calls
        self.step = self.swanlab_args.pop("step", None)
        if "project" not in self.swanlab_args:
            self.swanlab_args["project"] = "lm-eval-harness"

        # attach to the existing run if there is one, since swanlab.init
        # raises when a run is already active
        if swanlab.has_run():
            self.run = swanlab.get_run()
        else:
            self.run = swanlab.init(**self.swanlab_args)

        self.run.config["FRAMEWORK"] = "lm-evaluation-harness"

    def post_init(self, results: dict[str, Any]) -> None:
        self.results: dict[str, Any] = copy.deepcopy(results)
        self.task_names: list[str] = list(results.get("results", {}).keys())
        self.group_names: list[str] = list(results.get("groups", {}).keys())
        self.task_configs: dict[str, Any] = self.results.get("configs", {})

    def _flatten_results_for_log(self) -> dict[str, Any]:
        """Flatten nested {task: {metric: value}} into {task/metric: value} scalars."""
        flat: dict[str, Any] = {}
        for task_name, metrics in self.results.get("results", {}).items():
            if not isinstance(metrics, dict):
                continue
            for k, v in metrics.items():
                key, _ = remove_none_pattern(k)
                if isinstance(v, (int, float)):
                    flat[f"{task_name}/{key}"] = v
        return flat

    def log_eval_result(self) -> None:
        """Log aggregate eval metrics + run config to SwanLab."""
        try:
            self.run.config.update(
                {
                    "task_configs": self.task_configs,
                    "cli_configs": self.results.get("config", {}),
                }
            )
        except Exception:
            logger.exception("Failed to update SwanLab config")

        flat = self._flatten_results_for_log()
        if flat:
            self._swanlab.log(flat, step=self.step)

    def log_eval_samples(self, samples: dict[str, list[dict[str, Any]]]) -> None:
        """Log per-sample eval data to SwanLab.

        Sample logging is not implemented yet; this method only keeps the
        logger interface aligned with the other loggers.
        """
        logger.warning(
            "Sample logging to SwanLab is not implemented yet; "
            "only aggregate metrics are logged."
        )

    def finish(self) -> None:
        try:
            self._swanlab.finish()
        except Exception:
            logger.exception("SwanLab finish raised")
