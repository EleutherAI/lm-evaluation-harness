import pytest


pytest.importorskip("jsonschema")

from lm_eval.tasks.jsonschema_bench.metrics import json_validity, schema_compliance


OBJECT_SCHEMA = (
    '{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}'
)
NULL_SCHEMA = '{"type": "null"}'


@pytest.mark.parametrize(
    "prediction",
    [
        '{"a": 1}',
        '  {"a": 1}\n  ',
        "null",
        "true",
        '{"code": "```"}',
        '"```"',
        '```json\n{"a": 1}\n```',
        '```JSON\n{"a": 1}\n```',
        '```Json\n{"a": 1}\n```',
        '```json\r\n{"a": 1}\r\n```',
        '```json {"a": 1} ```',
        '```\n{"a": 1}\n```',
        '```{"a": 1}```',
        "```json\nnull\n```",
        '```json\n{"code": "```"}\n```',
    ],
)
def test_json_validity_accepts_valid_json_and_fences(prediction):
    assert json_validity([], [prediction]) is True


@pytest.mark.parametrize(
    "prediction",
    [
        "",
        "   ",
        'jso{"a": 1}nn',
        'json{"a": 1}',
        '{"a": 1}json',
        '{"a": 1}s',
        '```json\n{"a": 1}',
        '```{"a": 1}',
        '{"a": 1}```',
        "```json\n```",
        "```json   ```",
        '```python\n{"a": 1}\n```',
        '```json-schema\n{"a": 1}\n```',
        '```\njson\n{"a": 1}\n```',
        'Here is the object:\n```json\n{"a": 1}\n```',
        '```json\n{"a": 1}\n```\nDone.',
        '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```',
        '````json\n{"a": 1}\n````',
    ],
)
def test_json_validity_rejects_malformed_fences_and_stray_chars(prediction):
    assert json_validity([], [prediction]) is False


@pytest.mark.parametrize(
    ("schema", "prediction", "expected"),
    [
        (NULL_SCHEMA, "null", True),
        (NULL_SCHEMA, "```JSON\nnull\n```", True),
        (OBJECT_SCHEMA, '```json\n{"a": 1}\n```', True),
        (OBJECT_SCHEMA, '```JSON\n{"a": 1}\n```', True),
        (OBJECT_SCHEMA, '```\n{"a": 1}\n```', True),
        (OBJECT_SCHEMA, 'jso{"a": 1}nn', False),
        (OBJECT_SCHEMA, '```json\n{"a": 1}', False),
        (OBJECT_SCHEMA, '{"a": 1}```', False),
        (OBJECT_SCHEMA, '```json\n{"a": "wrong"}\n```', False),
    ],
)
def test_schema_compliance_fence_handling(schema, prediction, expected):
    assert schema_compliance([schema], [prediction]) is expected
