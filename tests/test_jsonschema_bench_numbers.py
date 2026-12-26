import pytest


pytest.importorskip("jsonschema")

from lm_eval.tasks.jsonschema_bench.metrics import json_validity, schema_compliance


@pytest.mark.parametrize("metric", [json_validity, schema_compliance])
@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_rejects_non_json_numbers(metric, constant):
    schema = '{"type": "object", "properties": {"score": {"type": "number"}}}'
    assert metric([schema], [f'{{"score": {constant}}}']) is False


@pytest.mark.parametrize("metric", [json_validity, schema_compliance])
def test_accepts_finite_numbers_and_quoted_constants(metric):
    prediction = '{"score": -1.5e2, "labels": ["NaN", "Infinity", "-Infinity"]}'
    assert metric(['{"type": "object"}'], [prediction]) is True
