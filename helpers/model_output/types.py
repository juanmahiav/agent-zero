"""Typed structures for model output normalization.

This module intentionally has no imports from agent/model runtime code so it can be
used by helpers, tests, plugins, and future provider adapters without import cycles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, TypedDict


class ChatChunk(TypedDict):
    """Simplified response chunk for chat models."""

    response_delta: str
    reasoning_delta: str


@dataclass(frozen=True)
class NormalizedToolRequest:
    """Agent Zero's canonical internal tool request shape."""

    tool_name: str
    tool_args: dict[str, Any]
    raw: Any = None
    source: str = "unknown"

    def as_tuple(self) -> tuple[str, dict[str, Any]]:
        return self.tool_name, dict(self.tool_args)

    def as_dict(self) -> dict[str, Any]:
        return {"tool_name": self.tool_name, "tool_args": dict(self.tool_args)}


@dataclass(frozen=True)
class ToolParseResult:
    """Result returned by a tool-output parser."""

    request: NormalizedToolRequest | None = None
    requests: list[NormalizedToolRequest] | None = None
    error: Exception | None = None
    parser_name: str = ""

    @property
    def matched(self) -> bool:
        return self.request is not None or bool(self.requests)


class ToolOutputParser(Protocol):
    """Protocol implemented by tool-output parsers."""

    name: str

    def parse(self, value: Any) -> ToolParseResult:
        ...


@dataclass
class StructuredOutputSpec:
    """Provider-neutral structured-output request.

    The v1.15 implementation is deliberately conservative. It provides a common
    representation for later provider adapters without forcing new behavior on
    existing callers.
    """

    mode: str = "none"
    schema: dict[str, Any] | None = None
    name: str | None = None
    strict: bool | None = None
    raw: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return self.mode not in ("", "none", None)
