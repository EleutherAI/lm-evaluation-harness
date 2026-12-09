"""Tests for generation-health reporting (see #3400)."""

import pytest

from lm_eval.api.instance import Instance
from lm_eval.evaluator_utils import (
    GenerationHealth,
    assess_generation_health,
)


def _instance(resps, filtered=None, gen_kwargs=None, doc_id=0, repeats=None):
    inst = Instance(
        request_type="generate_until",
        doc={},
        arguments=("prompt", gen_kwargs if gen_kwargs is not None else {}),
        idx=0,
        metadata=("task", doc_id, repeats if repeats is not None else 1),
    )
    inst.resps = resps
    inst.filtered_resps = filtered or {}
    return inst


class TestDenominators:
    """Requests, generations and documents are three different things."""

    def test_counts_requests_generations_and_documents_separately(self):
        # Two requests for one document, each sampled twice.
        instances = [
            _instance(["a", "b"], doc_id=0, repeats=2),
            _instance(["c", "d"], doc_id=0, repeats=2),
        ]
        health = assess_generation_health(instances)
        assert health.requests == 2
        assert health.generations == 4
        assert health.documents == 1

    def test_document_is_blank_only_when_all_its_requests_are(self):
        # The evaluator scores a document from all of its requests together,
        # so one answered request means the document is not blank.
        instances = [
            _instance([""], doc_id=0),
            _instance(["The answer is 7."], doc_id=0),
        ]
        health = assess_generation_health(instances)
        assert health.blank_requests == 1
        assert health.blank_documents == 0
        assert health.documents == 1

    def test_document_with_every_request_blank_counts(self):
        instances = [_instance([""], doc_id=0), _instance(["  "], doc_id=0)]
        health = assess_generation_health(instances)
        assert health.blank_documents == 1

    def test_distinguishes_missing_from_blank(self):
        # No response recorded at all is a different condition from an empty
        # response, and should not be reported as the model returning nothing.
        health = assess_generation_health(
            [_instance([], doc_id=0), _instance([""], doc_id=1)]
        )
        assert health.missing == 1
        assert health.blank_generations == 1
        assert health.generations == 1  # the missing one contributes none

    def test_padding_clones_are_excluded(self):
        # The evaluator pads the final request to even out ranks, appending
        # extra responses to the same instance. Anything beyond `repeats` is
        # padding, not data.
        health = assess_generation_health(
            [_instance(["a", "b", "pad", "pad"], repeats=2)]
        )
        assert health.generations == 2


class TestFilterDenominators:
    def test_each_filter_carries_its_own_denominator(self):
        instances = [
            _instance(["x"], {"strict-match": ["[invalid]"]}),
            _instance(["y"], {"strict-match": ["7"], "flexible-extract": ["7"]}),
        ]
        health = assess_generation_health(instances)
        assert health.filtered == {"strict-match": 2, "flexible-extract": 1}
        assert health.unparsed == {"strict-match": 1}
        assert health.worst_unparsed == ("strict-match", 0.5)

    def test_scalar_filtered_response(self):
        health = assess_generation_health([_instance(["x"], {"none": "[invalid]"})])
        assert health.unparsed == {"none": 1}

    def test_non_string_filtered_values_are_not_judged(self):
        # A task may filter to a number, a list of numbers, or something
        # custom. Guessing about an unknown type is how a diagnostic starts
        # inventing findings.
        class Custom:
            pass

        for value in (0, 7, 0.0, None, Custom(), [1, 2], {"a": 1}):
            health = assess_generation_health([_instance(["x"], {"f": value})])
            assert health.unparsed == {}, value
            assert health.filtered == {"f": 1}

    def test_empty_filtered_list_is_not_counted_as_unparsed(self):
        health = assess_generation_health([_instance(["x"], {"f": []})])
        assert health.unparsed == {}

    def test_filter_with_no_denominator_is_skipped_in_worst(self):
        health = GenerationHealth(unparsed={"ghost": 3}, filtered={})
        assert health.worst_unparsed == (None, 0.0)


class TestBudgetValidation:
    """A diagnostic must never be the thing that breaks the run."""

    @pytest.mark.parametrize(
        "value", [[1, 2], {"a": 1}, {1, 2}, object(), "512", 0, -1, None, 1.5]
    )
    def test_unusable_budget_values_never_raise_and_never_quote(self, value):
        health = assess_generation_health(
            [_instance([""], gen_kwargs={"max_gen_toks": value})]
        )
        assert health.budget is None

    def test_bool_is_not_accepted_as_an_integer_budget(self):
        health = assess_generation_health(
            [_instance([""], gen_kwargs={"max_gen_toks": True})]
        )
        assert health.budget is None

    def test_task_budget_is_used_when_present(self):
        health = assess_generation_health(
            [_instance([""], gen_kwargs={"max_gen_toks": 1024})]
        )
        assert health.budget == 1024

    def test_absent_budget_is_unknown_rather_than_guessed(self):
        health = assess_generation_health([_instance([""], gen_kwargs={})])
        assert health.budget is None
        assert health.budget_unknown is True

    def test_mixed_budgets_are_not_quoted(self):
        health = assess_generation_health(
            [
                _instance([""], gen_kwargs={"max_gen_toks": 32}),
                _instance([""], gen_kwargs={"max_gen_toks": 1024}),
            ]
        )
        assert health.budget is None


class TestMergeAcrossRanks:
    """One shard cannot describe the task; the gather is reduced with merge."""

    def test_clean_rank_and_blank_rank_combine_to_the_global_rate(self):
        rank0 = assess_generation_health(
            [_instance(["7"], doc_id=i) for i in range(10)]
        )
        rank1 = assess_generation_health([_instance([""], doc_id=i) for i in range(10)])
        assert rank0.blank_document_rate == 0.0
        assert rank1.blank_document_rate == 1.0
        total = rank0.merge(rank1)
        assert total.documents == 20
        assert total.blank_documents == 10
        assert total.blank_document_rate == 0.5
        # The clean rank alone would have reported nothing at all.
        assert rank0.observation("gsm8k_cot") is None
        assert total.observation("gsm8k_cot", world_size=2) is not None

    def test_empty_shard_contributes_nothing(self):
        populated = assess_generation_health([_instance([""], doc_id=0)])
        empty = assess_generation_health([])
        merged = populated.merge(empty)
        assert merged.documents == populated.documents
        assert merged.blank_documents == populated.blank_documents
        assert empty.observation("gsm8k_cot") is None

    def test_merge_unions_budgets_and_stops_quoting_when_they_differ(self):
        a = assess_generation_health(
            [_instance([""], gen_kwargs={"max_gen_toks": 256})]
        )
        b = assess_generation_health(
            [_instance([""], gen_kwargs={"max_gen_toks": 512})]
        )
        assert a.budget == 256
        assert a.merge(a).budget == 256
        assert a.merge(b).budget is None

    def test_merge_propagates_unknown_budget(self):
        known = assess_generation_health(
            [_instance([""], gen_kwargs={"max_gen_toks": 256})]
        )
        unknown = assess_generation_health([_instance([""], gen_kwargs={})])
        assert known.merge(unknown).budget is None

    def test_merge_sums_per_filter_counts_and_denominators(self):
        a = assess_generation_health(
            [_instance(["x"], {"strict-match": ["[invalid]"]})]
        )
        b = assess_generation_health([_instance(["x"], {"strict-match": ["7"]})])
        merged = a.merge(b)
        assert merged.filtered == {"strict-match": 2}
        assert merged.unparsed == {"strict-match": 1}

    def test_merge_does_not_mutate_either_operand(self):
        a = assess_generation_health([_instance(["x"], {"f": ["[invalid]"]})])
        b = assess_generation_health([_instance(["x"], {"f": ["[invalid]"]})])
        a.merge(b)
        assert a.unparsed == {"f": 1}
        assert b.unparsed == {"f": 1}


class TestObservationMakesNoUnsupportedClaim:
    """The message reports what was seen; scoring belongs to the task."""

    def _blank(self):
        return assess_generation_health(
            [
                _instance([""], doc_id=i, gen_kwargs={"max_gen_toks": 256})
                for i in range(10)
            ]
        )

    def test_states_the_observation_and_the_budget(self):
        message = self._blank().observation("gsm8k_cot")
        assert "10/10" in message
        assert "produced no text" in message
        assert "max_gen_toks was 256" in message

    def test_lists_candidate_causes_without_asserting_one(self):
        message = self._blank().observation("gsm8k_cot")
        for cause in ("budget consumed", "stop sequence", "refusal", "provider"):
            assert cause in message

    def test_does_not_claim_the_score_is_a_lower_bound(self):
        message = self._blank().observation("gsm8k_cot")
        assert "lower bound" not in message
        assert "incorrect" not in message
        assert "depends on this task" in message

    def test_mentions_rank_scope_only_when_distributed(self):
        health = self._blank()
        assert "4 ranks" in health.observation("gsm8k_cot", world_size=4)
        assert "ranks" not in health.observation("gsm8k_cot", world_size=1)

    def test_missing_responses_are_reported_as_incompleteness(self):
        health = assess_generation_health([_instance([], doc_id=i) for i in range(10)])
        message = health.observation("gsm8k_cot")
        assert "no recorded response" in message
        assert "incomplete" in message

    def test_degraded_sampling_is_reported_without_claiming_fewer_samples(self):
        # A filter may retain a blank sample rather than drop it, so the
        # effect on scoring is not knowable from here.
        health = assess_generation_health(
            [_instance(["", "", "", "", "7"], doc_id=i, repeats=5) for i in range(10)]
        )
        assert health.blank_document_rate == 0.0
        assert health.blank_generation_rate == 0.8
        message = health.observation("gsm8k_cot_self_consistency")
        assert "40/50" in message
        assert "fewer samples" not in message

    def test_silent_below_threshold(self):
        health = assess_generation_health(
            [_instance([""], doc_id=0)]
            + [_instance(["7"], doc_id=i) for i in range(1, 20)]
        )
        assert health.observation("gsm8k_cot") is None

    def test_silent_on_a_healthy_task(self):
        health = assess_generation_health(
            [
                _instance(["The answer is 7."], {"strict-match": ["7"]}, doc_id=i)
                for i in range(20)
            ]
        )
        assert health.observation("gsm8k_cot") is None

    def test_empty_task_does_not_divide_by_zero(self):
        health = GenerationHealth()
        assert health.blank_document_rate == 0.0
        assert health.blank_generation_rate == 0.0
        assert health.worst_unparsed == (None, 0.0)
        assert health.budget is None
        assert health.observation("gsm8k_cot") is None


class TestConfigurablePlaceholder:
    """`api_models` substitutes a configurable placeholder for null content."""

    def test_non_default_placeholder_counts_as_blank(self, monkeypatch):
        # A user who sets it to a non-empty sentinel must not thereby defeat
        # the detection.
        monkeypatch.setenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", "NO_ANSWER")
        health = assess_generation_health(
            [_instance(["NO_ANSWER"]), _instance(["The answer is 7."])]
        )
        assert health.blank_requests == 1
        assert health.requests == 2

    def test_placeholder_is_read_at_call_time_not_import_time(self, monkeypatch):
        # The value is read when the assessment runs, so a placeholder set
        # after this module was imported is still honoured. Reading it at
        # import time would have ignored it, and would have forced tests to
        # reload the module -- which creates a second class identity and
        # quietly breaks unrelated tests.
        plain = assess_generation_health([_instance(["SENTINEL"])])
        assert plain.blank_requests == 0

        monkeypatch.setenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", "SENTINEL")
        assert assess_generation_health([_instance(["SENTINEL"])]).blank_requests == 1

        monkeypatch.delenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER")
        assert assess_generation_health([_instance(["SENTINEL"])]).blank_requests == 0
