"""Conservative provider-neutral structured-output helpers."""

from __future__ import annotations

from typing import Any

from .types import StructuredOutputSpec


def normalize_structured_output_spec(value: Any = None, **kwargs: Any) -> StructuredOutputSpec:
    """Normalize a caller/provider structured-output hint into a neutral spec.

    This is intentionally additive for v1.15. Unknown shapes are preserved in
    `raw` and produce a soft no-op spec rather than raising.
    """

    if isinstance(value, StructuredOutputSpec):
        return value

    if value is None and not kwargs:
        return StructuredOutputSpec()

    source = dict(value) if isinstance(value, dict) else {}
    source.update(kwargs)

    response_format = source.get("response_format")
    if isinstance(response_format, dict):
        fmt_type = response_format.get("type")
        if fmt_type == "json_schema":
            json_schema = response_format.get("json_schema") or {}
            if isinstance(json_schema, dict):
                return StructuredOutputSpec(
                    mode="json_schema",
                    schema=json_schema.get("schema") if isinstance(json_schema.get("schema"), dict) else None,
                    name=json_schema.get("name") if isinstance(json_schema.get("name"), str) else None,
                    strict=json_schema.get("strict") if isinstance(json_schema.get("strict"), bool) else None,
                    raw=value,
                )
        if fmt_type == "json_object":
            return StructuredOutputSpec(mode="json_object", raw=value)

    schema = source.get("schema") or source.get("json_schema")
    if isinstance(schema, dict):
        return StructuredOutputSpec(
            mode=source.get("mode", "json_schema"),
            schema=schema,
            name=source.get("name") if isinstance(source.get("name"), str) else None,
            strict=source.get("strict") if isinstance(source.get("strict"), bool) else None,
            raw=value,
        )

    return StructuredOutputSpec(raw=value)


def apply_structured_output_kwargs(
    kwargs: dict[str, Any], spec: StructuredOutputSpec | dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return kwargs with conservative structured-output defaults applied.

    Existing provider-specific kwargs always win. This helper currently supports
    OpenAI-compatible `response_format` shapes and otherwise returns kwargs
    unchanged. It is safe to call even when no structured output is requested.
    """

    result = dict(kwargs)
    normalized = normalize_structured_output_spec(spec)
    if not normalized.enabled or "response_format" in result:
        return result

    if normalized.mode == "json_object":
        result["response_format"] = {"type": "json_object"}
    elif normalized.mode == "json_schema" and normalized.schema:
        json_schema: dict[str, Any] = {"schema": normalized.schema}
        if normalized.name:
            json_schema["name"] = normalized.name
        if normalized.strict is not None:
            json_schema["strict"] = normalized.strict
        result["response_format"] = {"type": "json_schema", "json_schema": json_schema}

    return result
