"""Structured error helpers for KCP tools."""

from __future__ import annotations

from typing import Any


def ok(data: Any = None, **extra: Any) -> dict[str, Any]:
    """Return a success envelope."""
    result: dict[str, Any] = {"ok": True}
    if data is not None:
        result["data"] = data
    result.update(extra)
    return result


def err(code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Return a structured error envelope (never raise across MCP)."""
    payload: dict[str, Any] = {
        "ok": False,
        "error": {"code": code, "message": message},
    }
    payload.update(extra)
    return payload
