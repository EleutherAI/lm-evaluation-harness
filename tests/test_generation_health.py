"""Tests for generation-health reporting (see #3400)."""

import importlib

from lm_eval.api.instance import Instance
from lm_eval.evaluator_utils import (
    GenerationHealth,
    assess_generation_health,
    effective_generation_budget,
)


def _instance(resps, filtered=None, gen_kwargs=None):
    inst = Instance(
        request_type="generate_until",
        doc={},
        arguments=("prompt", gen_kwargs if gen_kwargs is not None else {}),
        idx=0,
        metadata=("task", 0, 1),
    )
    inst.resps = resps
    inst.filtered_resps = filtered or {}
    return inst


class TestAssessGenerationHealth:
    def test_counts_blank_documents(self):
        instances = [
            _instance([""]),
            _instance(["   "]),
            _instance([None]),
            _instance(["The answer is 7."]),
        ]
        health = assess_generation_health(instances)
        assert health.documents == 4
        assert health.blank_documents == 3
        assert health.blank_document_rate == 0.75

    def test_skips_instances_with_no_response_at_all(self):
        # An instance never sent to the model belongs in neither the numerator
        # nor the denominator.
        health = assess_generation_health([_instance([]), _instance(["ok"])])
        assert health.documents == 1
        assert health.blank_documents == 0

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
        assert health.blank_documents == 0
        assert not health.unparsed


class TestRepeatedGenerations:
    """`repeats > 1` puts several samples on one instance via resps.append."""

    def test_partially_blank_document_is_not_counted_as_blank(self):
        health = assess_generation_health([_instance(["", "", "", "", "7"])])
        assert health.documents == 1
        assert health.generations == 5
        assert health.blank_documents == 0  # it still scores
        assert health.blank_generations == 4  # but on one sample, not five

    def test_fully_blank_document_counts_in_both(self):
        health = assess_generation_health([_instance(["", "", ""])])
        assert health.blank_documents == 1
        assert health.blank_generations == 3

    def test_degraded_sampling_warns_even_when_every_document_scores(self):
        # Four of five samples empty on every document: no document is
        # unscoreable, so the document-level rate is zero, but the vote each
        # document gets is nothing like the one that was requested.
        health = assess_generation_health(
            [_instance(["", "", "", "", "7"]) for _ in range(10)]
        )
        assert health.blank_document_rate == 0.0
        assert health.blank_generation_rate == 0.8
        message = health.warning("gsm8k_cot_self_consistency", 256)
        assert message is not None
        assert "40/50" in message
        assert "fewer samples than requested" in message


class TestEffectiveGenerationBudget:
    """121 task configs set max_gen_toks; the model default is not it."""

    def test_task_generation_kwargs_win_over_the_model_default(self):
        instances = [_instance([""], gen_kwargs={"max_gen_toks": 1024})]
        assert effective_generation_budget(instances, 256) == 1024

    def test_falls_back_to_the_model_default_when_task_is_silent(self):
        assert effective_generation_budget([_instance([""])], 256) == 256

    def test_mixed_budgets_report_nothing(self):
        instances = [
            _instance([""], gen_kwargs={"max_gen_toks": 32}),
            _instance([""], gen_kwargs={"max_gen_toks": 1024}),
        ]
        assert effective_generation_budget(instances, 256) is None

    def test_unknown_model_default_reports_nothing(self):
        assert effective_generation_budget([_instance([""])], None) is None

    def test_non_integer_budget_reports_nothing(self):
        instances = [_instance([""], gen_kwargs={"max_gen_toks": "lots"})]
        assert effective_generation_budget(instances, 256) is None


class TestWarning:
    def test_blank_documents_warn_and_name_the_budget(self):
        health = GenerationHealth(
            documents=10, generations=10, blank_documents=9, blank_generations=9
        )
        message = health.warning("gsm8k_cot", 256)
        assert message is not None
        assert "9/10" in message
        assert "max_gen_toks=256" in message
        assert "lower bound" in message

    def test_omits_the_budget_when_it_cannot_be_established(self):
        health = GenerationHealth(
            documents=10, generations=10, blank_documents=9, blank_generations=9
        )
        message = health.warning("gsm8k_cot", None)
        assert "max_gen_toks is the usual fix" in message  # still advises
        assert "max_gen_toks=" not in message  # but names no value

    def test_mentions_the_shard_only_in_a_distributed_run(self):
        health = GenerationHealth(
            documents=10, generations=10, blank_documents=9, blank_generations=9
        )
        assert "rank 0 of 4" in health.warning("gsm8k_cot", 256, world_size=4)
        assert "rank 0" not in health.warning("gsm8k_cot", 256, world_size=1)

    def test_unparsed_warns_when_generations_are_not_blank(self):
        health = GenerationHealth(
            documents=10, generations=10, unparsed={"strict-match": 4}
        )
        message = health.warning("gsm8k_cot", 512)
        assert message is not None
        assert "strict-match" in message
        assert "4/10" in message

    def test_blank_takes_precedence_over_unparsed(self):
        # A blank document names one specific cause. An unparsed answer is
        # ambiguous between two. Report the specific one.
        health = GenerationHealth(
            documents=10,
            generations=10,
            blank_documents=8,
            blank_generations=8,
            unparsed={"strict-match": 10},
        )
        assert "produced no text" in health.warning("gsm8k_cot", 256)

    def test_silent_below_threshold(self):
        health = GenerationHealth(
            documents=100,
            generations=100,
            blank_documents=5,
            blank_generations=5,
            unparsed={"strict-match": 9},
        )
        assert health.warning("gsm8k_cot", 1024) is None

    def test_silent_on_a_healthy_task(self):
        health = GenerationHealth(documents=50, generations=50)
        assert health.warning("gsm8k_cot", 1024) is None

    def test_empty_task_does_not_divide_by_zero(self):
        health = GenerationHealth()
        assert health.blank_document_rate == 0.0
        assert health.blank_generation_rate == 0.0
        assert health.worst_unparsed == (None, 0.0)
        assert health.warning("gsm8k_cot", 256) is None


class TestConfigurablePlaceholder:
    def test_non_default_placeholder_counts_as_blank(self, monkeypatch):
        # api_models substitutes os.environ["LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER"]
        # for a null completion. A user who sets it to a non-empty sentinel
        # must not thereby defeat the detection.
        monkeypatch.setenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", "NO_ANSWER")
        from lm_eval import evaluator_utils

        importlib.reload(evaluator_utils)
        try:
            health = evaluator_utils.assess_generation_health(
                [_instance(["NO_ANSWER"]), _instance(["The answer is 7."])]
            )
            assert health.blank_documents == 1
            assert health.documents == 2
        finally:
            monkeypatch.delenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER")
            importlib.reload(evaluator_utils)
