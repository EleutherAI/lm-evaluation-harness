import random
import re

from lm_eval.loggers.evaluation_tracker import GeneralConfigTracker


def test_fallback_model_name_preserves_evaluation_rng():
    tracker = GeneralConfigTracker()
    state = random.getstate()
    try:
        tracker.log_experiment_args(
            model_source="CUSTOM",
            model_args="",
            system_instruction=None,
            chat_template=None,
            fewshot_as_multiturn=False,
        )
        assert random.getstate() == state
        assert re.fullmatch(r"[a-z0-9]{8}", tracker.model_name or "")
    finally:
        random.setstate(state)
