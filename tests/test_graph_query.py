"""Tests for Graph Query guardrails."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from kcp.manifest import load_cartridge
from kcp.store import KcpStore
from kcp.tools.graph_query import graph_query


@pytest.fixture
def store(mini_test_path: Path) -> KcpStore:
    return KcpStore.from_cartridge(load_cartridge(mini_test_path))


REJECT_CASES = [
    ("INSERT DATA", "INSERT DATA { <http://ex/a> <http://ex/p> <http://ex/o> }"),
    ("DELETE WHERE", "DELETE WHERE { ?s ?p ?o }"),
    ("LOAD", "LOAD <http://example.com/data.ttl>"),
    ("DROP GRAPH", "DROP GRAPH <http://example.com/g>"),
    (
        "semicolon-smuggled",
        "SELECT ?s WHERE { ?s ?p ?o } ; INSERT DATA { <http://ex/a> <http://ex/p> <http://ex/o> }",
    ),
]


@pytest.mark.parametrize("label,sparql", REJECT_CASES, ids=[c[0] for c in REJECT_CASES])
def test_table_driven_rejection(store: KcpStore, label: str, sparql: str) -> None:
    result = graph_query(store, sparql)
    assert result["ok"] is False
    assert result["error"]["code"] == "query_rejected"
    assert result["error"]["message"]


def test_result_cap_sets_truncated(store: KcpStore) -> None:
    result = graph_query(
        store,
        "SELECT ?s ?p ?o WHERE { ?s ?p ?o }",
        result_cap=3,
    )
    assert result["ok"] is True
    data = result["data"]
    assert data["form"] == "select"
    assert len(data["bindings"]) == 3
    assert data["truncated"] is True


def test_timeout_returns_structured_error(store: KcpStore) -> None:
    class SlowStore:
        def query(self, sparql: str):
            time.sleep(0.5)
            return store.query(sparql)

    result = graph_query(SlowStore(), "SELECT ?s WHERE { ?s ?p ?o }", timeout_s=0.05)  # type: ignore[arg-type]
    assert result["ok"] is False
    assert result["error"]["code"] == "timeout"


def test_allowed_select_works(store: KcpStore) -> None:
    result = graph_query(
        store,
        "SELECT ?s WHERE { ?s a <https://kcp.dev/mini-test#Molecule> } LIMIT 5",
    )
    assert result["ok"] is True
    assert result["data"]["form"] == "select"
    assert len(result["data"]["bindings"]) >= 1
    assert result["data"]["truncated"] is False
