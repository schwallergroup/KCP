"""Tests for Write Path."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from kcp.manifest import Cartridge, load_cartridge
from kcp.store import GRAPH_ABOX, GRAPH_TBOX, GRAPH_VALIDATED, KcpStore
from kcp.tools.graph_query import graph_query
from kcp.tools.write import assert_knowledge, provenance_query, retract, validate

WATER = "https://kcp.dev/mini-test#water"
ACID = "https://kcp.dev/mini-test#Acid"
BASE = "https://kcp.dev/mini-test#Base"
CHEMICAL_ENTITY = "https://kcp.dev/mini-test#ChemicalEntity"
HAS_NOTE = "https://kcp.dev/schema#hasNote"
NOTE_TEXT = "session note about water"


@pytest.fixture
def mini(mini_test_path: Path) -> tuple[KcpStore, Cartridge]:
    cartridge = load_cartridge(mini_test_path)
    store = KcpStore.from_cartridge(cartridge)
    return store, cartridge


def _ask_note(store: KcpStore) -> bool:
    result = graph_query(
        store,
        f'ASK {{ <{WATER}> <{HAS_NOTE}> "{NOTE_TEXT}" }}',
    )
    assert result["ok"] is True
    return bool(result["data"]["boolean"])


def test_assert_pending_invisible_to_graph_query(mini: tuple[KcpStore, Cartridge], frozen_clock) -> None:
    store, cartridge = mini
    result = assert_knowledge(
        store,
        cartridge,
        [{"s": "mini:water", "p": "kcp:hasNote", "o": NOTE_TEXT}],
        rationale="note from session",
        confidence=0.8,
        clock=frozen_clock,
    )
    assert result["ok"] is True
    stmt_ids = result["data"]["statement_ids"]
    assert len(stmt_ids) == 1

    prov = provenance_query(store, stmt_ids[0])
    assert prov["ok"] is True
    assert prov["data"]["validationStatus"] == "pending"
    assert prov["data"]["generatedAtTime"] == "2026-08-05T12:00:00Z"
    assert prov["data"]["object"]["value"] == NOTE_TEXT

    assert _ask_note(store) is False


def test_forbidden_predicate_rejected_at_assert(mini: tuple[KcpStore, Cartridge], frozen_clock) -> None:
    store, cartridge = mini
    result = assert_knowledge(
        store,
        cartridge,
        [
            {
                "s": "mini:Solvent",
                "p": "rdfs:subClassOf",
                "o": {"value": "mini:Acid", "type": "uri"},
            }
        ],
        rationale="schema edit",
        confidence=0.9,
        clock=frozen_clock,
    )
    assert result["ok"] is False
    assert result["error"]["code"] == "forbidden_predicate"


def test_validate_shacl_reject_and_visibility_flip(mini: tuple[KcpStore, Cartridge], frozen_clock) -> None:
    store, cartridge = mini

    # Shape-violating: new ChemicalEntity without rdfs:label.
    bad = assert_knowledge(
        store,
        cartridge,
        [
            {
                "s": "mini:unlabeledEntity",
                "p": "rdf:type",
                "o": {"value": "mini:ChemicalEntity", "type": "uri"},
            }
        ],
        rationale="missing label",
        confidence=0.5,
        clock=frozen_clock,
    )
    assert bad["ok"] is True
    bad_ids = bad["data"]["statement_ids"]
    rejected = validate(store, cartridge, bad_ids)
    assert rejected["ok"] is True
    assert rejected["data"]["status"] == "rejected"
    assert rejected["data"]["stage"] == "shacl"
    assert rejected["data"]["reports"]
    prov = provenance_query(store, bad_ids[0])
    assert prov["data"]["validationStatus"] == "rejected"
    ask_bad = graph_query(
        store,
        f"ASK {{ <https://kcp.dev/mini-test#unlabeledEntity> a <{CHEMICAL_ENTITY}> }}",
    )
    assert ask_bad["data"]["boolean"] is False

    # Clean path: visibility flip.
    good = assert_knowledge(
        store,
        cartridge,
        [{"s": "mini:water", "p": "kcp:hasNote", "o": NOTE_TEXT}],
        rationale="clean note",
        confidence=0.7,
        clock=frozen_clock,
    )
    assert good["ok"] is True
    good_ids = good["data"]["statement_ids"]
    assert _ask_note(store) is False
    passed = validate(store, cartridge, good_ids)
    assert passed["ok"] is True
    assert passed["data"]["status"] == "passed"
    assert _ask_note(store) is True
    assert store.count_quads(GRAPH_VALIDATED) >= 1


def test_owl_inconsistency_reject_leaves_store_clean(mini: tuple[KcpStore, Cartridge], frozen_clock) -> None:
    store, cartridge = mini
    before_tbox = store.graph_hash(GRAPH_TBOX)
    before_abox = store.graph_hash(GRAPH_ABOX)
    before_validated = store.graph_hash(GRAPH_VALIDATED)

    result = assert_knowledge(
        store,
        cartridge,
        [
            {
                "s": "mini:water",
                "p": "rdf:type",
                "o": {"value": "mini:Acid", "type": "uri"},
            },
            {
                "s": "mini:water",
                "p": "rdf:type",
                "o": {"value": "mini:Base", "type": "uri"},
            },
        ],
        rationale="force inconsistency",
        confidence=0.6,
        clock=frozen_clock,
    )
    assert result["ok"] is True
    ids = result["data"]["statement_ids"]
    out = validate(store, cartridge, ids)
    assert out["ok"] is True
    assert out["data"]["status"] == "rejected"
    assert out["data"]["stage"] == "owl_consistency"

    assert store.graph_hash(GRAPH_TBOX) == before_tbox
    assert store.graph_hash(GRAPH_ABOX) == before_abox
    assert store.graph_hash(GRAPH_VALIDATED) == before_validated
    ask = graph_query(
        store,
        f"ASK {{ <{WATER}> a <{ACID}> . <{WATER}> a <{BASE}> }}",
    )
    assert ask["data"]["boolean"] is False


def test_retract_removes_triple_and_provenance(mini: tuple[KcpStore, Cartridge], frozen_clock) -> None:
    store, cartridge = mini
    asserted = assert_knowledge(
        store,
        cartridge,
        [{"s": "mini:water", "p": "kcp:hasNote", "o": NOTE_TEXT}],
        rationale="to retract",
        confidence=0.5,
        clock=frozen_clock,
    )
    stmt_id = asserted["data"]["statement_ids"][0]
    assert validate(store, cartridge, [stmt_id])["data"]["status"] == "passed"
    assert _ask_note(store) is True

    removed = retract(store, [stmt_id])
    assert removed["ok"] is True
    assert _ask_note(store) is False
    assert provenance_query(store, stmt_id)["ok"] is False

    unknown = retract(store, ["https://kcp.dev/stmt/does-not-exist"])
    assert unknown["ok"] is False
    assert unknown["error"]["code"] == "not_found"


def test_random_assert_validate_retract_preserves_tbox_abox(mini: tuple[KcpStore, Cartridge], frozen_clock) -> None:
    store, cartridge = mini
    before_tbox = store.graph_hash(GRAPH_TBOX)
    before_abox = store.graph_hash(GRAPH_ABOX)
    rng = random.Random(42)
    live: list[str] = []

    for i in range(20):
        op = rng.choice(["assert", "validate", "retract"])
        if op == "assert" or not live:
            note = f"note-{i}"
            res = assert_knowledge(
                store,
                cartridge,
                [{"s": "mini:water", "p": "kcp:hasNote", "o": note}],
                rationale=f"r{i}",
                confidence=0.5,
                clock=frozen_clock,
            )
            assert res["ok"] is True
            live.extend(res["data"]["statement_ids"])
        elif op == "validate":
            pending = list(live)
            if pending:
                pick = rng.sample(pending, k=min(len(pending), rng.randint(1, 2)))
                validate(store, cartridge, pick)
        else:
            pick = rng.choice(live)
            out = retract(store, [pick])
            if out["ok"]:
                live.remove(pick)

    assert store.graph_hash(GRAPH_TBOX) == before_tbox
    assert store.graph_hash(GRAPH_ABOX) == before_abox
