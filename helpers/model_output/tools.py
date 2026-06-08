"""Tool-call parsing and normalization registry.

The registry keeps Agent Zero's existing native JSON protocol as the canonical
shape while allowing additional provider shapes, such as OpenAI-style tool_calls,
to be normalized in one place.
"""

from __future__ import annotations

import json
from typing import Any

from helpers.dirty_json import DirtyJson

from .types import NormalizedToolRequest, ToolOutputParser, ToolParseResult


class ToolParserRegistry:
    def __init__(self) -> None:
        self._parsers: list[ToolOutputParser] = []

    def register(self, parser: ToolOutputParser) -> None:
        self._parsers.append(parser)

    def parse(self, value: Any) -> ToolParseResult:
        last_error: Exception | None = None
        for parser in self._parsers:
            try:
                result = parser.parse(value)
            except Exception as exc:  # parser bugs should not break fallback paths
                last_error = exc
                continue
            if result.error is not None:
                last_error = result.error
            if result.matched:
                return result
        return ToolParseResult(error=last_error, parser_name="registry")


class NativeA0ToolParser:
    name = "a0_native"

    def parse(self, value: Any) -> ToolParseResult:
        if not isinstance(value, dict):
            return ToolParseResult(parser_name=self.name)
        try:
            request = normalize_native_tool_request(value, source=self.name)
        except ValueError as exc:
            return ToolParseResult(error=exc, parser_name=self.name)
        return ToolParseResult(request=request, parser_name=self.name)


class OpenAIToolCallParser:
    name = "openai_tool_calls"

    def parse(self, value: Any) -> ToolParseResult:
        tool_calls = _field(value, "tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            return ToolParseResult(parser_name=self.name)

        requests: list[NormalizedToolRequest] = []
        for tool_call in tool_calls:
            function = _field(tool_call, "function")
            if function is None:
                return ToolParseResult(
                    error=ValueError("OpenAI tool call must include a function"),
                    parser_name=self.name,
                )

            name = _field(function, "name")
            if not isinstance(name, str) or not name:
                return ToolParseResult(
                    error=ValueError("OpenAI tool call function must include a name"),
                    parser_name=self.name,
                )

            arguments = _field(function, "arguments", {})
            args: dict[str, Any]
            if isinstance(arguments, dict):
                args = dict(arguments)
            elif isinstance(arguments, str):
                try:
                    args = _parse_arguments_string(arguments)
                except ValueError as exc:
                    return ToolParseResult(error=exc, parser_name=self.name)
            else:
                return ToolParseResult(
                    error=ValueError("OpenAI tool call arguments must be a dict or string"),
                    parser_name=self.name,
                )

            requests.append(
                normalize_native_tool_request(
                    {"tool_name": name, "tool_args": args}, source=self.name
                )
            )

        return ToolParseResult(
            request=requests[0] if len(requests) == 1 else None,
            requests=requests,
            parser_name=self.name,
        )


class FunctionCallParser:
    name = "function_call"

    def parse(self, value: Any) -> ToolParseResult:
        function = _field(value, "function_call")
        if function is None:
            return ToolParseResult(parser_name=self.name)
        name = _field(function, "name")
        if not isinstance(name, str) or not name:
            return ToolParseResult(
                error=ValueError("function_call must include a name"),
                parser_name=self.name,
            )
        arguments = _field(function, "arguments", {})
        if isinstance(arguments, dict):
            args = dict(arguments)
        elif isinstance(arguments, str):
            try:
                args = _parse_arguments_string(arguments)
            except ValueError as exc:
                return ToolParseResult(error=exc, parser_name=self.name)
        else:
            return ToolParseResult(
                error=ValueError("function_call arguments must be a dict or string"),
                parser_name=self.name,
            )
        return ToolParseResult(
            request=normalize_native_tool_request(
                {"tool_name": name, "tool_args": args}, source=self.name
            ),
            parser_name=self.name,
        )


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _parse_arguments_string(arguments: str) -> dict[str, Any]:
    if not arguments.strip():
        return {}
    try:
        parsed = json.loads(arguments)
    except Exception:
        parsed = DirtyJson.parse_string(arguments)
    if not isinstance(parsed, dict):
        raise ValueError("Tool call arguments must parse to a dictionary")
    return parsed


def normalize_native_tool_request(
    tool_request: Any, *, source: str = "native"
) -> NormalizedToolRequest:
    """Normalize existing A0-style tool requests.

    This intentionally preserves the pre-existing helper semantics:
    - accepts `tool_name`/`tool_args`;
    - falls back to `tool`/`args`;
    - supports `tool_name:action` suffix;
    - copies `method` into `action` when no explicit action exists.
    """

    if not isinstance(tool_request, dict):
        raise ValueError("Tool request must be a dictionary")
    tool_name = tool_request.get("tool_name")
    if not tool_name or not isinstance(tool_name, str):
        tool_name = tool_request.get("tool")
    if not tool_name or not isinstance(tool_name, str):
        raise ValueError("Tool request must have a tool_name (type string) field")
    tool_args = tool_request.get("tool_args")
    if not isinstance(tool_args, dict):
        tool_args = tool_request.get("args")
    if not isinstance(tool_args, dict):
        raise ValueError("Tool request must have a tool_args (type dictionary) field")
    tool_args = dict(tool_args)
    if ":" in tool_name:
        tool_name, action = tool_name.split(":", 1)
        if not tool_name or not action:
            raise ValueError("tool_name method suffix must include tool and action")
        tool_args.setdefault("action", action)
    method = tool_args.get("method")
    if "action" not in tool_args and isinstance(method, str) and method:
        tool_args["action"] = method
    return NormalizedToolRequest(
        tool_name=tool_name, tool_args=tool_args, raw=tool_request, source=source
    )


def default_tool_parser_registry() -> ToolParserRegistry:
    registry = ToolParserRegistry()
    registry.register(NativeA0ToolParser())
    registry.register(OpenAIToolCallParser())
    registry.register(FunctionCallParser())
    return registry


_DEFAULT_REGISTRY = default_tool_parser_registry()


def normalize_tool_request(tool_request: Any) -> tuple[str, dict[str, Any]]:
    result = _DEFAULT_REGISTRY.parse(tool_request)
    if result.request is not None:
        return result.request.as_tuple()
    if result.requests:
        return result.requests[0].as_tuple()
    if result.error is not None:
        raise result.error
    raise ValueError("Tool request must have a tool_name (type string) field")


def parse_tool_requests(tool_request: Any) -> list[NormalizedToolRequest]:
    result = _DEFAULT_REGISTRY.parse(tool_request)
    if result.requests is not None:
        return list(result.requests)
    if result.request is not None:
        return [result.request]
    if result.error is not None:
        raise result.error
    return []


def parse_tool_request(tool_request: Any) -> NormalizedToolRequest | None:
    requests = parse_tool_requests(tool_request)
    return requests[0] if requests else None
