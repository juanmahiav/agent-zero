from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers.model_output.tools import normalize_tool_request, parse_tool_request


def test_native_tool_request_is_canonical() -> None:
    assert normalize_tool_request({"tool_name": "response", "tool_args": {"text": "ok"}}) == (
        "response",
        {"text": "ok"},
    )


def test_openai_tool_calls_normalize_to_a0_shape() -> None:
    request = parse_tool_request(
        {
            "tool_calls": [
                {
                    "function": {
                        "name": "response",
                        "arguments": '{"text":"ok"}',
                    }
                }
            ]
        }
    )

    assert request is not None
    assert request.as_dict() == {"tool_name": "response", "tool_args": {"text": "ok"}}
    assert request.source == "openai_tool_calls"


def test_openai_tool_call_arguments_accept_dirty_json() -> None:
    assert normalize_tool_request(
        {
            "tool_calls": [
                {
                    "function": {
                        "name": "response",
                        "arguments": '{text: "ok",}',
                    }
                }
            ]
        }
    ) == ("response", {"text": "ok"})


def test_function_call_normalizes_to_a0_shape() -> None:
    assert normalize_tool_request(
        {"function_call": {"name": "response", "arguments": {"text": "ok"}}}
    ) == ("response", {"text": "ok"})


def test_nested_json_string_value_is_preserved() -> None:
    assert normalize_tool_request(
        {"tool_name": "response", "tool_args": {"text": '{"a":1}'}}
    ) == ("response", {"text": '{"a":1}'})


def test_unknown_shape_raises_value_error() -> None:
    with pytest.raises(ValueError):
        normalize_tool_request({"not_a_tool": True})
