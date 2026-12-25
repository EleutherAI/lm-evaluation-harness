import json

import pytest


pytest.importorskip("jsonschema")

from lm_eval.tasks.jsonschema_bench.metrics import schema_compliance


UUID = "123e4567-e89b-12d3-a456-426614174000"


def _complies(schema, value):
    return schema_compliance([json.dumps(schema)], [json.dumps({"x": value})])


def _object_with(x_schema):
    return {"type": "object", "properties": {"x": x_schema}, "required": ["x"]}


@pytest.mark.parametrize(
    "fmt, value, expected",
    [
        ("ipv4", "192.168.1.1", True),
        ("ipv4", "999.1.1.1", False),
        ("ipv6", "2001:db8::1", True),
        ("ipv6", "192.168.1.1", False),
        ("ipv6", "fe80::1%eth0", False),
        ("uuid", UUID, True),
        ("uuid", "not-a-uuid", False),
        ("uuid", UUID.replace("-", ""), False),
        ("uuid", f"{{{UUID}}}", False),
        ("uuid", f"urn:uuid:{UUID}", False),
    ],
)
def test_schema_compliance_checks_format(fmt, value, expected):
    schema = _object_with({"type": "string", "format": fmt})
    assert _complies(schema, value) is expected


def test_schema_compliance_tries_other_anyof_branches():
    schema = _object_with({"anyOf": [{"format": "ipv4"}, {"const": "localhost"}]})
    assert _complies(schema, "localhost") is True


def test_schema_compliance_ignores_format_for_non_strings():
    schema = _object_with({"type": ["string", "null"], "format": "uuid"})
    assert _complies(schema, None) is True
