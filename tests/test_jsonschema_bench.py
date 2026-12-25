import json

import pytest

from lm_eval.tasks.jsonschema_bench.metrics import schema_compliance


@pytest.mark.parametrize(
    ("format_name", "value"),
    [
        ("ipv4", "192.168.1.1"),
        ("ipv6", "2001:db8::1"),
        ("uuid", "123e4567-e89b-12d3-a456-426614174000"),
    ],
)
def test_schema_compliance_accepts_builtin_string_formats(format_name, value):
    schema = json.dumps({"type": "string", "format": format_name})
    assert schema_compliance([schema], [json.dumps(value)])
