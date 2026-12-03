import argparse
import json
from pathlib import Path

from lm_eval._cli.subcommand import SubCommand


class Rescore(SubCommand):
    """Score a task's saved generation samples."""

    def __init__(self, subparsers: argparse._SubParsersAction):
        self._parser = subparsers.add_parser(
            "rescore",
            help="Score saved text generations without loading a model",
        )
        self._add_args()
        self._parser.set_defaults(func=self._execute)

    def _add_args(self) -> None:
        self._parser.add_argument("--task", required=True, help="Task name")
        self._parser.add_argument(
            "--samples_file", required=True, type=Path, help="JSONL from --log_samples"
        )
        self._parser.add_argument("--include_path", help="Custom task directory")
        self._parser.add_argument(
            "--limit", type=float, help="The original run's document limit, if used"
        )
        self._parser.add_argument("--output_path", type=Path, help="Write results JSON")

    def _execute(self, args: argparse.Namespace) -> None:
        from lm_eval.rescore import rescore
        from lm_eval.tasks import TaskManager
        from lm_eval.utils import handle_non_serializable, make_table

        try:
            if (
                args.output_path
                and args.output_path.resolve() == args.samples_file.resolve()
            ):
                raise ValueError("The output path must differ from the sample file")
            results = rescore(
                args.task,
                args.samples_file,
                task_manager=TaskManager(include_path=args.include_path),
                limit=args.limit,
            )
            if args.output_path:
                args.output_path.write_text(
                    json.dumps(results, indent=2, default=handle_non_serializable)
                    + "\n",
                    encoding="utf-8",
                )
        except (OSError, ValueError) as err:
            self._parser.error(str(err))
        print(make_table(results))
