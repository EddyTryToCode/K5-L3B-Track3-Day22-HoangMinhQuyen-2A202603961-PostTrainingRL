"""Unit tests for Bonus S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity": -24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_valid_json_accepted(text, answer):
    assert parse_json_net_quantity(text) == int(answer)
    assert verify_json_net_quantity(text, answer, False) == 1.0


def test_duplicate_keys_rejected():
    text = '{"net_quantity": 10, "net_quantity": 135}'
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, "135", False) == 0.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": true}', "1"),
    ('{"net_quantity": false}', "0"),
])
def test_bool_values_rejected(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, False) == 0.0


@pytest.mark.parametrize("text,answer,truncated", [
    ('{"net_quantity": 135.0}', "135", False),
    ('{"net_quantity": "135"}', "135", False),
    ('{"net_quantity": 135, "extra": 1}', "135", False),
    ('{"quantity": 135}', "135", False),
    ('{"net_quantity": 134}', "135", False),
    ('{"net_quantity": 135}', "135", True),
    ('not json 135', "135", False),
    ('[135]', "135", False),
])
def test_invalid_or_wrong_values_rejected(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0
