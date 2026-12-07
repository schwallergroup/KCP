"""Tests for Reasoning."""

from __future__ import annotations

from pathlib import Path

import pytest

from kcp.manifest import Cartridge, load_cartridge
from kcp.store import GRAPH_INFERRED, GRAPH_TBOX, KcpStore
from kcp.tools.graph_query import graph_query
from kcp.tools.reason import reason

SOLVENT = "https://kcp.dev/mini-test#Solvent"
CHEMICAL_ENTITY = "https://kcp.dev/mini-test#ChemicalEntity"
MOLECULE = "https://kcp.dev/mini-test#Molecule"
RDFS_SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"


@pytest.fixture
def mini(mini_test_path: Path) -> tuple[KcpStore, Cartridge]:
    cartridge = load_cartridge(mini_test_path)
    store = KcpStore.from_cartridge(cartridge)
    return store, cartridge


def test_subsumption_chain_a_sub_b_sub_c(mini: tuple[KcpStore, Cartridge]) -> None:
    store, cartridge = mini
    # Solvent ⊑ Molecule ⊑ ChemicalEntity ⇒ Solvent ⊑ ChemicalEntity
    result = reason(
        store,
        cartridge,
        "subsumption",
        {"sub": "mini:Solvent", "sup": "mini:ChemicalEntity"},
    )
    assert result["ok"] is True
    assert result["data"]["entailed"] is True

    mid = reason(
        store,
        cartridge,
        "subsumption",
        {"sub": SOLVENT, "sup": MOLECULE},
    )
    assert mid["ok"] is True
    assert mid["data"]["entailed"] is True


def test_mini_inconsistent_is_rejected(mini_inconsistent_path: Path) -> None:
    cartridge = load_cartridge(mini_inconsistent_path)
    store = KcpStore.from_cartridge(cartridge)
    result = reason(store, cartridge, "check_consistency", {})
    assert result["ok"] is True
    assert result["data"]["consistent"] is False
    assert result["data"].get("explanations")


def test_inferred_edges_visible_to_graph_query(mini: tuple[KcpStore, Cartridge]) -> None:
    store, cartridge = mini
    # Direct Solvent⊑ChemicalEntity is NOT in tbox (only via Molecule).
    ask = f"ASK {{ <{SOLVENT}> <{RDFS_SUBCLASS_OF}> <{CHEMICAL_ENTITY}> }}"
    before = graph_query(store, ask)
    assert before["ok"] is True
    assert before["data"]["boolean"] is False

    result = reason(
        store,
        cartridge,
        "subsumption",
        {"sub": "mini:Solvent", "sup": "mini:ChemicalEntity"},
    )
    assert result["ok"] is True
    assert result["data"]["entailed"] is True

    after = graph_query(store, ask)
    assert after["ok"] is True
    assert after["data"]["boolean"] is True

    assert store.count_quads(GRAPH_INFERRED) >= 1
    assert len(store.graph_hash(GRAPH_TBOX)) == 64
