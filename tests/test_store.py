"""Tests for Store."""

from __future__ import annotations

from pathlib import Path

from kcp.manifest import load_cartridge
from kcp.store import (
    GRAPH_ABOX,
    GRAPH_TBOX,
    KcpStore,
    authored_graph_iri,
)


def test_select_and_ask_return_expected_rows(mini_test_path: Path) -> None:
    cartridge = load_cartridge(mini_test_path)
    store = KcpStore.from_cartridge(cartridge)

    select = store.query("SELECT ?s WHERE { ?s a <https://kcp.dev/mini-test#Solvent> }")
    assert select.form == "select"
    iris = {row["s"]["value"] for row in select.bindings}
    assert "https://kcp.dev/mini-test#water" in iris
    assert "https://kcp.dev/mini-test#ethanol" in iris

    ask = store.query('ASK { <https://kcp.dev/mini-test#water> <https://kcp.dev/mini-test#smiles> "O" }')
    assert ask.form == "ask"
    assert ask.boolean is True


def test_queries_see_nothing_from_authored(mini_test_path: Path) -> None:
    cartridge = load_cartridge(mini_test_path)
    store = KcpStore.from_cartridge(cartridge)

    secret_iri = "https://kcp.dev/mini-test#authoredOnly"
    store.add_triple(
        secret_iri,
        "http://www.w3.org/2000/01/rdf-schema#label",
        ("should-not-appear", None, None),
        authored_graph_iri("test"),
    )
    assert store.count_quads(authored_graph_iri("test")) == 1

    result = store.query('SELECT ?s WHERE { ?s <http://www.w3.org/2000/01/rdf-schema#label> "should-not-appear" }')
    assert result.bindings == []

    ask = store.query(f"ASK {{ <{secret_iri}> ?p ?o }}")
    assert ask.boolean is False


def test_read_only_graphs_never_change_across_queries(mini_test_path: Path) -> None:
    cartridge = load_cartridge(mini_test_path)
    store = KcpStore.from_cartridge(cartridge)
    before_tbox = store.graph_hash(GRAPH_TBOX)
    before_abox = store.graph_hash(GRAPH_ABOX)

    store.query("SELECT ?s ?p ?o WHERE { ?s ?p ?o } LIMIT 5")
    store.add_triple(
        "https://kcp.dev/mini-test#x",
        "http://www.w3.org/2000/01/rdf-schema#label",
        ("y", None, None),
        authored_graph_iri("test"),
    )
    store.query("ASK { ?s ?p ?o }")

    assert store.graph_hash(GRAPH_TBOX) == before_tbox
    assert store.graph_hash(GRAPH_ABOX) == before_abox
