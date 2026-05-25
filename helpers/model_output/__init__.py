"""Model output normalization helpers for Agent Zero."""

from .types import ChatChunk, NormalizedToolRequest, StructuredOutputSpec, ToolParseResult
from .tools import normalize_tool_request, parse_tool_request, ToolParserRegistry
from .stream import ModelOutputStreamState
from .structured import normalize_structured_output_spec, apply_structured_output_kwargs

__all__ = [
    "ChatChunk",
    "NormalizedToolRequest",
    "StructuredOutputSpec",
    "ToolParseResult",
    "ToolParserRegistry",
    "ModelOutputStreamState",
    "normalize_tool_request",
    "parse_tool_request",
    "normalize_structured_output_spec",
    "apply_structured_output_kwargs",
]
