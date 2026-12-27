import io
import sys

from lm_eval._cli import HarnessCLI
from lm_eval.utils import setup_logging


def cli_evaluate() -> None:
    """Main CLI entry point."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Before Python 3.15, piped output on Windows uses a legacy encoding that
        # cannot represent the arrows in the results table.
        sys.stdout.reconfigure(encoding="utf-8")
    setup_logging()
    parser = HarnessCLI()
    args = parser.parse_args()
    parser.execute(args)


if __name__ == "__main__":
    cli_evaluate()
