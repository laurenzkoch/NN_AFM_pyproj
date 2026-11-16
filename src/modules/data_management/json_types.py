"""Shared types for JSON-compatible metadata and metrics."""

type JSONValue = (
    str | int | float | bool | None | list[JSONValue] | dict[str, JSONValue]
)
