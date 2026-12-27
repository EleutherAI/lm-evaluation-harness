"""Offline parity checks for RULER QA distractor selection."""

import random

import pytest

from lm_eval.tasks.ruler import qa_utils


def test_small_context_does_not_scan_the_whole_corpus(monkeypatch):
    class IndexedDocuments(list):
        def __iter__(self):
            pytest.fail("building a short prompt scanned all documents")

    monkeypatch.setattr(qa_utils.random, "sample", random.Random(0).sample)
    docs = IndexedDocuments(map(str, range(10000)))
    qas = [{"query": "Where?", "outputs": ["Paris"], "context": [10, 35]}]
    prompt, outputs = qa_utils.generate_input_output(0, 8, qas, docs)
    assert prompt.count("Document ") == 8
    assert outputs == ["Paris"]


@pytest.mark.parametrize("size", [12, 51, 1000])
@pytest.mark.parametrize(
    ("context", "more"),
    [
        ([0, 1, 2], []),
        ([9, 3], [4, 2]),
        ([1, 1, 5], [1, 2]),
        ([11], [9, 10]),
    ],
)
def test_distractors_match_explicit_pool_for_fixed_seed(
    monkeypatch, size, context, more
):
    docs = [f"passage {i}" for i in range(size)]
    qas = [{"query": "Q", "outputs": ["A"], "context": context, "more_context": more}]
    excluded = context + more
    pool = [i for i in range(size) if i not in excluded]
    for seed in range(10):
        rng = random.Random(seed)
        reference = random.Random(seed)
        monkeypatch.setattr(qa_utils.random, "sample", rng.sample)
        for count in [len(excluded) + 1, size - 1]:
            indices = excluded + reference.sample(pool, count - len(excluded))
            random.Random(qa_utils.SEED).shuffle(indices)
            expected = "\n\n".join(
                qa_utils.DOCUMENT_PROMPT.format(i=i, document=docs[idx])
                for i, idx in enumerate(indices, start=1)
            )
            prompt, _ = qa_utils.generate_input_output(0, count, qas, docs)
            assert prompt == qa_utils.TEMPLATE.format(context=expected, query="Q")
            assert rng.getstate() == reference.getstate()
