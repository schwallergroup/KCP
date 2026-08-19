"""
Sub-phase 4: Graph Query with Guardrails

Implements guarded `graph_query(sparql)`: SELECT/ASK/CONSTRUCT only,
timeout, and result cap.
"""

from __future__ import annotations

import re
import concurrent.futures
from typing import Any

from kcp.errors import err, ok
from kcp.store import KcpStore

DEFAULT_TIMEOUT_S = 2.0
DEFAULT_RESULT_CAP = 100

_COMMENT_RE = re.compile(r"(^|\n)\s*#.*?$", re.MULTILINE)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

# Update / write forms that must be rejected.
_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("INSERT DATA", re.compile(r"\bINSERT\s+DATA\b", re.IGNORECASE)),
    ("DELETE WHERE", re.compile(r"\bDELETE\s+WHERE\b", re.IGNORECASE)),
    ("LOAD", re.compile(r"\bLOAD\b", re.IGNORECASE)),
    ("DROP GRAPH", re.compile(r"\bDROP\s+(SILENT\s+)?GRAPH\b", re.IGNORECASE)),
    ("CLEAR", re.compile(r"\bCLEAR\b", re.IGNORECASE)),
    ("CREATE", re.compile(r"\bCREATE\s+(SILENT\s+)?GRAPH\b", re.IGNORECASE)),
    ("MOVE", re.compile(r"\bMOVE\b", re.IGNORECASE)),
    ("COPY", re.compile(r"\bCOPY\b", re.IGNORECASE)),
    ("ADD", re.compile(r"\bADD\b", re.IGNORECASE)),
    ("DELETE DATA", re.compile(r"\bDELETE\s+DATA\b", re.IGNORECASE)),
    ("INSERT", re.compile(r"\bINSERT\b", re.IGNORECASE)),
    ("DELETE", re.compile(r"\bDELETE\b", re.IGNORECASE)),
    ("WITH", re.compile(r"\bWITH\b", re.IGNORECASE)),
]

_ALLOWED_FORMS = ("SELECT", "ASK", "CONSTRUCT", "DESCRIBE")


def _strip_comments(sparql: str) -> str:
    text = _BLOCK_COMMENT_RE.sub(" ", sparql)
    text = _COMMENT_RE.sub("\n", text)
    return text


def classify_query(sparql: str) -> str | None:
    """Return SELECT|ASK|CONSTRUCT|DESCRIBE or None if unrecognized/disallowed."""
    cleaned = _strip_comments(sparql).strip()
    if not cleaned:
        return None
    # Reject semicolon-smuggled multi-statements (after first significant token).
    # Allow semicolons inside property paths / prefixes only at top level by
    # checking for a second SPARQL verb after `;`.
    if _has_smuggled_update(cleaned):
        return None
    for pattern_name, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(cleaned):
            return None
    m = re.match(
        r"^(PREFIX\s+\w*:\s*<[^>]*>\s*|BASE\s*<[^>]*>\s*)*"
        r"(SELECT|ASK|CONSTRUCT|DESCRIBE)\b",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None
    return m.group(2).upper()


def _has_smuggled_update(cleaned: str) -> bool:
    """Detect `;` followed by another SPARQL operation (update smuggling)."""
    # Split on semicolons that are not inside <...> IRIs or quotes.
    parts: list[str] = []
    buf: list[str] = []
    in_iri = False
    in_str: str | None = None
    i = 0
    while i < len(cleaned):
        ch = cleaned[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(cleaned):
                buf.append(cleaned[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if in_iri:
            buf.append(ch)
            if ch == ">":
                in_iri = False
            i += 1
            continue
        if ch in ("'", '"'):
            in_str = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "<":
            in_iri = True
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))

    if len(parts) <= 1:
        return False

    update_or_query = re.compile(
        r"\b(SELECT|ASK|CONSTRUCT|DESCRIBE|INSERT|DELETE|LOAD|DROP|CLEAR|"
        r"CREATE|MOVE|COPY|ADD|WITH)\b",
        re.IGNORECASE,
    )
    # First part is the main query; any later part that starts a new op is smuggling.
    for part in parts[1:]:
        if update_or_query.search(part):
            return True
    return False


def reject_reason(sparql: str) -> str | None:
    """Human-readable rejection reason, or None if the query is allowed."""
    cleaned = _strip_comments(sparql).strip()
    if not cleaned:
        return "empty query"
    if _has_smuggled_update(cleaned):
        return "semicolon-smuggled update or multi-statement query"
    for name, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(cleaned):
            return f"disallowed SPARQL form: {name}"
    form = classify_query(sparql)
    if form is None:
        return "only SELECT, ASK, and CONSTRUCT queries are allowed"
    if form == "DESCRIBE":
        return "DESCRIBE is not allowed; use SELECT, ASK, or CONSTRUCT"
    return None


def graph_query(
    store: KcpStore,
    sparql: str,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    result_cap: int = DEFAULT_RESULT_CAP,
) -> dict[str, Any]:
    """Execute a guarded SPARQL query; always returns a structured envelope."""
    reason = reject_reason(sparql)
    if reason is not None:
        return err("query_rejected", reason)

    form = classify_query(sparql)
    assert form is not None  # guarded by reject_reason

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(store.query, sparql)
            try:
                result = future.result(timeout=timeout_s)
            except concurrent.futures.TimeoutError:
                return err("timeout", f"query exceeded timeout of {timeout_s}s")
    except Exception as exc:  # noqa: BLE001 — surface as structured error
        return err("query_error", str(exc))

    if result.form == "ask":
        return ok({"form": "ask", "boolean": result.boolean, "truncated": False})

    if result.form == "construct":
        triples = result.triples
        truncated = len(triples) > result_cap
        if truncated:
            triples = triples[:result_cap]
        return ok({"form": "construct", "triples": triples, "truncated": truncated})

    # select
    bindings = result.bindings
    truncated = len(bindings) > result_cap
    if truncated:
        bindings = bindings[:result_cap]
    return ok({"form": "select", "bindings": bindings, "truncated": truncated})
