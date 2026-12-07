"""Flat RAG baseline tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from mcp.client import Client

from kcp.eval.dispatch import ToolDispatcher
from kcp.manifest import load_cartridge
from kcp.server import create_server
from kcp.store import KcpStore
from kcp.tools.flat_search import flat_search


@pytest.fixture
def store(mini_test_path: Path) -> KcpStore:
    return KcpStore.from_cartridge(load_cartridge(mini_test_path))


def test_flat_search_has_no_iri(store: KcpStore) -> None:
    result = flat_search(store, "aspirin", k=5)
    assert result["ok"] is True
    hits = result["data"]
    assert hits
    for hit in hits:
        assert "iri" not in hit
        assert "http" not in hit["text"].lower()
        assert "text" in hit and "score" in hit


def test_flat_search_does_not_inherit_structured_search_fields() -> None:
    """semantic_search returns synonyms/SMILES; the flat baseline must not."""
    from kcp.store import GRAPH_ABOX
    from kcp.tools.search import clear_search_caches

    iri = "http://purl.obolibrary.org/obo/CHEBI_15366"
    s = KcpStore()
    s.add_triple(
        iri,
        "http://www.w3.org/2000/01/rdf-schema#label",
        ("acetic acid", None, None),
        GRAPH_ABOX,
    )
    s.add_triple(
        iri,
        "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym",
        ("ethanoic acid", None, None),
        GRAPH_ABOX,
    )
    s.add_triple(
        iri,
        "https://w3id.org/chemrof/smiles_string",
        ("CC(=O)O", None, None),
        GRAPH_ABOX,
    )
    clear_search_caches()

    hits = flat_search(s, "acetic acid", k=5)["data"]
    assert hits
    for hit in hits:
        assert set(hit) == {"text", "score"}
        assert "ethanoic acid" not in hit["text"]
        assert "CC(=O)O" not in hit["text"]


@pytest.mark.asyncio
async def test_flat_rag_lists_only_flat_search(mini_test_path: Path) -> None:
    server = create_server(mini_test_path, access_mode="flat_rag")
    async with Client(server) as client:
        listed = await client.list_tools()
        tools = listed.tools if hasattr(listed, "tools") else listed
        names = frozenset(t.name for t in tools)
        assert names == frozenset({"flat_search"})


def test_flat_rag_dispatcher_blocks_graph_tools(mini_test_path: Path) -> None:
    d = ToolDispatcher(mini_test_path, access_mode="flat_rag")
    assert d.tool_names == frozenset({"flat_search"})
    g = d.call("graph_query", {"sparql": "SELECT * WHERE { ?s ?p ?o }"})
    assert g["ok"] is False
    assert g["error"]["code"] == "tool_not_available"
    assert "flat_rag" in g["error"]["message"]
    s = d.call("semantic_search", {"query": "x"})
    assert s["ok"] is False
    assert s["error"]["code"] == "tool_not_available"
