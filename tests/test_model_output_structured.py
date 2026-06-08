from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from helpers.model_output.structured import (
    apply_structured_output_kwargs,
    normalize_structured_output_spec,
)


def test_no_structured_output_is_noop() -> None:
    assert apply_structured_output_kwargs({"temperature": 0}) == {"temperature": 0}


def test_existing_response_format_wins() -> None:
    kwargs = {"response_format": {"type": "json_object"}}
    spec = {"schema": {"type": "object"}, "name": "x"}
    assert apply_structured_output_kwargs(kwargs, spec) is not kwargs
    assert apply_structured_output_kwargs(kwargs, spec) == kwargs


def test_json_schema_spec_maps_to_openai_compatible_response_format() -> None:
    result = apply_structured_output_kwargs(
        {},
        {"schema": {"type": "object"}, "name": "tool_request", "strict": True},
    )
    assert result == {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "schema": {"type": "object"},
                "name": "tool_request",
                "strict": True,
            },
        }
    }


def test_json_object_response_format_normalizes() -> None:
    spec = normalize_structured_output_spec({"response_format": {"type": "json_object"}})
    assert spec.mode == "json_object"
    assert spec.enabled


def test_structured_output_alias_is_stripped_and_applied_to_model_kwargs() -> None:
    import models

    result = models._prepare_chat_call_kwargs(
        {
            "stream": True,
            "temperature": 0,
            "structured_output": {"schema": {"type": "object"}, "name": "answer"},
        }
    )

    assert "stream" not in result
    assert "structured_output" not in result
    assert result["temperature"] == 0
    assert result["response_format"]["type"] == "json_schema"
    assert result["response_format"]["json_schema"]["name"] == "answer"


def test_a0_structured_output_preferred_over_alias() -> None:
    import models

    result = models._prepare_chat_call_kwargs(
        {
            "structured_output": {"mode": "json_object"},
            "a0_structured_output": {"schema": {"type": "object"}, "name": "preferred"},
        }
    )

    assert result["response_format"]["type"] == "json_schema"
    assert result["response_format"]["json_schema"]["name"] == "preferred"
