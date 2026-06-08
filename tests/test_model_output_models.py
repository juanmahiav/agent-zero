from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import models


def test_parse_chunk_normalizes_openai_tool_calls_to_a0_json() -> None:
    chunk = {
        "choices": [
            {
                "delta": {},
                "message": {
                    "tool_calls": [
                        {
                            "function": {
                                "name": "response",
                                "arguments": '{"text":"ok"}',
                            }
                        }
                    ]
                },
            }
        ]
    }

    parsed = models._parse_chunk(chunk)

    assert parsed["reasoning_delta"] == ""
    assert parsed["response_delta"] == '{"tool_name": "response", "tool_args": {"text": "ok"}}'


def test_parse_chunk_preserves_provider_reasoning_field_alias() -> None:
    parsed = models._parse_chunk(
        {"choices": [{"delta": {"content": "answer", "reasoning": "why"}, "message": {}}]}
    )

    assert parsed == {"response_delta": "answer", "reasoning_delta": "why"}


def test_parse_chunk_accumulates_streaming_openai_tool_call_fragments() -> None:
    accumulator = models._StreamingToolCallAccumulator()
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "response", "arguments": ""},
                            }
                        ]
                    },
                    "message": {},
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '{"text":'}}
                        ]
                    },
                    "message": {},
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"ok"}'}}
                        ]
                    },
                    "message": {},
                }
            ]
        },
    ]

    parsed = [models._parse_chunk(chunk, accumulator) for chunk in chunks]

    assert parsed[0] == {"response_delta": "", "reasoning_delta": ""}
    assert parsed[1] == {"response_delta": "", "reasoning_delta": ""}
    assert parsed[2] == {
        "reasoning_delta": "",
        "response_delta": '{"tool_name": "response", "tool_args": {"text": "ok"}}',
    }
