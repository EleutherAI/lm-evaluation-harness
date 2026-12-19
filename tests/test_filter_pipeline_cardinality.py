import pytest

from lm_eval.api.instance import Instance
from lm_eval.filters import build_filter_ensemble


def _instances():
    return [
        Instance("generate_until", {"id": i}, ("prompt", {}), i, resps=[text])
        for i, text in enumerate(["FIRST", "SECOND"])
    ]


@pytest.mark.parametrize("count", [0, 1, 3])
def test_pipeline_rejects_wrong_document_count_without_partial_assignment(count):
    instances = _instances()
    pipeline = build_filter_ensemble(
        "answers",
        [("custom", {"filter_fn": lambda resps, docs: iter(["answer"] * count)})],
    )
    with pytest.raises(ValueError, match=r"answers.*CustomFilter.*2"):
        pipeline.apply(instances)
    assert all(instance.filtered_resps == {} for instance in instances)


def test_invalid_intermediate_stage_never_reaches_doc_dependent_filter():
    called = []
    pipeline = build_filter_ensemble(
        "answers",
        [
            ("custom", {"filter_fn": lambda resps, docs: resps[:1]}),
            ("custom", {"filter_fn": lambda resps, docs: called.append(docs) or resps}),
        ],
    )
    with pytest.raises(ValueError, match="CustomFilter"):
        pipeline.apply(_instances())
    assert called == []


def test_valid_lazy_pipeline_preserves_document_alignment():
    instances = _instances()
    pipeline = build_filter_ensemble(
        "answers", [("lowercase", None), ("take_first", None)]
    )
    pipeline.apply(instances)
    assert [instance.filtered_resps["answers"] for instance in instances] == [
        "first",
        "second",
    ]


def test_empty_instance_batch_does_not_invoke_filters():
    pipeline = build_filter_ensemble(
        "answers", [("custom", {"filter_fn": lambda resps, docs: pytest.fail("empty")})]
    )
    pipeline.apply([])
