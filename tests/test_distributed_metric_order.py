import pytest

from lm_eval.evaluator import _merge_rank_metrics


@pytest.mark.parametrize(("size", "ranks"), [(8, 2), (9, 2), (9, 4), (3, 4)])
def test_positional_scores_match_single_rank(size, ranks):
    key = ("acc", "none")
    values = [int(i % 3 == 0) for i in range(size)]
    shards = [
        {key: [(i, values[i]) for i in range(r, size, ranks)]} for r in range(ranks)
    ]
    merged = _merge_rank_metrics(shards)
    assert merged[key] == values


def test_sparse_metrics_use_document_positions_within_each_filter():
    a = ("acc", "greedy")
    b = ("acc", "majority")
    shards = [
        {a: [(3, {"response": "three"}), (6, {"response": "six"})]},
        {a: [(1, {"response": "one"})], b: [(4, (True, 2))]},
        {},
    ]
    assert _merge_rank_metrics(shards) == {
        a: [{"response": "one"}, {"response": "three"}, {"response": "six"}],
        b: [(True, 2)],
    }
