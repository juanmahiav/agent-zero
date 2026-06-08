from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers.model_output.tools import (
    normalize_tool_request,
    parse_tool_request,
    parse_tool_requests,
)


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


def test_openai_multiple_tool_calls_are_preserved_in_order() -> None:
    requests = parse_tool_requests(
        {
            "tool_calls": [
                {"function": {"name": "response", "arguments": '{"text":"one"}'}},
                {
                    "function": {
                        "name": "notify_user",
                        "arguments": {"message": "two"},
                    }
                },
            ]
        }
    )

    assert [request.as_dict() for request in requests] == [
        {"tool_name": "response", "tool_args": {"text": "one"}},
        {"tool_name": "notify_user", "tool_args": {"message": "two"}},
    ]
    assert [request.source for request in requests] == [
        "openai_tool_calls",
        "openai_tool_calls",
    ]
    assert (
        parse_tool_request(
            {"tool_calls": [{"function": {"name": "response", "arguments": {}}}]}
        ).tool_name
        == "response"
    )


def test_malformed_openai_tool_call_arguments_raise_value_error() -> None:
    with pytest.raises(ValueError, match="OpenAI tool call arguments"):
        parse_tool_requests(
            {"tool_calls": [{"function": {"name": "response", "arguments": 123}}]}
        )


def test_malformed_function_call_arguments_raise_value_error() -> None:
    with pytest.raises(ValueError, match="function_call arguments"):
        parse_tool_requests({"function_call": {"name": "response", "arguments": 123}})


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
