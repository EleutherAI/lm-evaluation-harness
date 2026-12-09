"""Tests for generation-health reporting (see #3400)."""

from lm_eval.api.instance import Instance
from lm_eval.evaluator_utils import (
    GenerationHealth,
    assess_generation_health,
)


def _instance(resps, filtered=None):
    inst = Instance(
        request_type="generate_until",
        doc={},
        arguments=("prompt", {}),
        idx=0,
        metadata=("task", 0, 1),
    )
    inst.resps = resps
    inst.filtered_resps = filtered or {}
    return inst


class TestAssessGenerationHealth:
    def test_counts_blank_generations(self):
        instances = [
            _instance([""]),
            _instance(["   "]),
            _instance([None]),
            _instance(["The answer is 7."]),
        ]
        health = assess_generation_health(instances)
        assert health.total == 4
        assert health.blank == 3
        assert health.blank_rate == 0.75

    def test_skips_instances_with_no_response_at_all(self):
        # An instance never sent to the model should not count towards either
        # the numerator or the denominator.
        health = assess_generation_health([_instance([]), _instance(["ok"])])
        assert health.total == 1
        assert health.blank == 0

    def test_counts_unparsed_per_filter(self):
        instances = [
            _instance(["thinking..."], {"strict-match": ["[invalid]"]}),
            _instance(["thinking..."], {"strict-match": ["[invalid]"]}),
            _instance(["The answer is 7."], {"strict-match": ["7"]}),
        ]
        health = assess_generation_health(instances)
        assert health.unparsed == {"strict-match": 2}
        assert health.worst_unparsed == ("strict-match", 2 / 3)

    def test_handles_scalar_filtered_response(self):
        health = assess_generation_health([_instance(["x"], {"none": "[invalid]"})])
        assert health.unparsed == {"none": 1}

    def test_healthy_task_has_no_findings(self):
        instances = [_instance(["The answer is 7."], {"strict-match": ["7"]})]
        health = assess_generation_health(instances)
        assert health.blank == 0
        assert not health.unparsed


class TestWarning:
    def test_blank_generations_warn_and_name_the_budget(self):
        health = GenerationHealth(total=10, blank=9)
        message = health.warning("gsm8k_cot", 256)
        assert message is not None
        assert "9/10" in message
        assert "max_gen_toks=256" in message
        assert "lower bound" in message

    def test_blank_warning_omits_budget_when_unknown(self):
        message = GenerationHealth(total=10, blank=9).warning("gsm8k_cot", None)
        assert message is not None
        assert "max_gen_toks" in message  # still advises the knob
        assert "max_gen_toks=" not in message  # but asserts no value

    def test_unparsed_warns_when_generations_are_not_blank(self):
        health = GenerationHealth(total=10, blank=0, unparsed={"strict-match": 4})
        message = health.warning("gsm8k_cot", 512)
        assert message is not None
        assert "strict-match" in message
        assert "4/10" in message

    def test_blank_takes_precedence_over_unparsed(self):
        # Blank output names a specific cause; an unparsed answer is
        # ambiguous. Report the specific one.
        health = GenerationHealth(total=10, blank=8, unparsed={"strict-match": 10})
        message = health.warning("gsm8k_cot", 256)
        assert "were empty" in message

    def test_silent_below_threshold(self):
        health = GenerationHealth(total=100, blank=5, unparsed={"strict-match": 9})
        assert health.warning("gsm8k_cot", 1024) is None

    def test_silent_on_a_healthy_task(self):
        assert GenerationHealth(total=50).warning("gsm8k_cot", 1024) is None

    def test_empty_task_does_not_divide_by_zero(self):
        health = GenerationHealth()
        assert health.blank_rate == 0.0
        assert health.worst_unparsed == (None, 0.0)
        assert health.warning("gsm8k_cot", 256) is None


class TestConfigurablePlaceholder:
    def test_non_default_placeholder_counts_as_blank(self, monkeypatch):
        # api_models substitutes os.environ["LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER"]
        # for a null completion. A user who sets it to a non-empty sentinel
        # must not thereby defeat the detection.
        monkeypatch.setenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", "NO_ANSWER")
        import importlib

        from lm_eval import evaluator_utils

        importlib.reload(evaluator_utils)
        try:
            health = evaluator_utils.assess_generation_health(
                [_instance(["NO_ANSWER"]), _instance(["The answer is 7."])]
            )
            assert health.blank == 1
            assert health.total == 2
        finally:
            monkeypatch.delenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER")
            importlib.reload(evaluator_utils)
