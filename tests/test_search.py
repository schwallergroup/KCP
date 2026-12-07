"""Tests for Semantic Search."""

from __future__ import annotations

from pathlib import Path

import pytest

from kcp.manifest import load_cartridge
from kcp.store import KcpStore
from kcp.tools.search import semantic_search

ASPIRIN_IRI = "https://kcp.dev/mini-test#aspirin"


@pytest.fixture
def store(mini_test_path: Path) -> KcpStore:
    return KcpStore.from_cartridge(load_cartridge(mini_test_path))


def test_known_query_ranks_aspirin_first(store: KcpStore) -> None:
    result = semantic_search(store, "aspirin", k=5)
    assert result["ok"] is True
    hits = result["data"]
    assert hits
    assert hits[0]["iri"] == ASPIRIN_IRI
    assert hits[0]["label"] == "aspirin"


def test_repeat_query_is_order_stable(store: KcpStore) -> None:
    a = semantic_search(store, "acid", k=10)
    b = semantic_search(store, "acid", k=10)
    assert a["ok"] is True and b["ok"] is True
    assert [h["iri"] for h in a["data"]] == [h["iri"] for h in b["data"]]
    assert [h["score"] for h in a["data"]] == [h["score"] for h in b["data"]]


def test_paraphrase_keyword_misses_vector_finds(store: KcpStore) -> None:
    paraphrase = "acetylsalicylic painkiller"
    bm25 = semantic_search(store, paraphrase, k=5)
    assert bm25["ok"] is True
    bm25_iris = [h["iri"] for h in bm25["data"]]
    assert ASPIRIN_IRI not in bm25_iris

    target = [1.0, 0.0, 0.0, 0.0]
    other = [0.0, 1.0, 0.0, 0.0]

    def synonym_embedder(text: str) -> list[float]:
        lowered = text.lower()
        if "acetylsalicylic" in lowered or lowered == "aspirin":
            return target
        return other

    hybrid = semantic_search(store, paraphrase, k=5, embedder=synonym_embedder)
    assert hybrid["ok"] is True
    assert hybrid["data"][0]["iri"] == ASPIRIN_IRI


def test_embedder_called_once_per_document(store: KcpStore) -> None:
    from kcp.tools.search import clear_search_caches

    clear_search_caches()
    counts: dict[str, int] = {}

    def counting(text: str) -> list[float]:
        counts[text] = counts.get(text, 0) + 1
        h = abs(hash(text)) % (10**9)
        return [((h >> i) & 255) / 255.0 for i in range(0, 32, 8)]

    for q in ("aspirin", "acid", "aspirin"):
        result = semantic_search(store, q, k=5, embedder=counting)
        assert result["ok"] is True
    doc_keys = [k for k in counts if k not in ("aspirin", "acid")]
    assert doc_keys
    assert all(counts[k] == 1 for k in doc_keys)


def test_cached_queries_identical_ordering(store: KcpStore) -> None:
    from kcp.tools.search import clear_search_caches

    clear_search_caches()
    a = semantic_search(store, "acid", k=10)
    b = semantic_search(store, "acid", k=10)
    assert [h["iri"] for h in a["data"]] == [h["iri"] for h in b["data"]]
    assert [h["score"] for h in a["data"]] == [h["score"] for h in b["data"]]


def test_indexes_exact_synonym_and_smiles() -> None:
    from kcp.store import GRAPH_ABOX, KcpStore
    from kcp.tools.search import clear_search_caches

    iri = "http://purl.obolibrary.org/obo/CHEBI_30089"
    other = "http://purl.obolibrary.org/obo/CHEBI_15377"
    store = KcpStore()
    store.add_triple(
        iri,
        "http://www.w3.org/2000/01/rdf-schema#label",
        ("acetate", None, None),
        GRAPH_ABOX,
    )
    store.add_triple(
        iri,
        "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym",
        ("ethanoate", None, None),
        GRAPH_ABOX,
    )
    store.add_triple(
        iri,
        "https://w3id.org/chemrof/smiles_string",
        ("CC(=O)[O-]", None, None),
        GRAPH_ABOX,
    )
    store.add_triple(
        other,
        "http://www.w3.org/2000/01/rdf-schema#label",
        ("water", None, None),
        GRAPH_ABOX,
    )
    clear_search_caches()
    by_syn = semantic_search(store, "ethanoate", k=5)
    assert by_syn["ok"] is True
    assert by_syn["data"][0]["iri"] == iri
    by_smi = semantic_search(store, "CC(=O)[O-]", k=5)
    assert by_smi["ok"] is True
    assert by_smi["data"][0]["iri"] == iri


def _conjugate_store():
    """Two ChEBI-shaped entities: label + exact synonym + SMILES."""
    from kcp.store import GRAPH_ABOX, KcpStore
    from kcp.tools.search import clear_search_caches

    rows = [
        (
            "http://purl.obolibrary.org/obo/CHEBI_100241",
            "ciprofloxacin",
            ["1-cyclopropyl-6-fluoro-4-oxo-7-(piperazin-1-yl)quinoline-3-carboxylic acid"],
            "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
        ),
        (
            "http://purl.obolibrary.org/obo/CHEBI_15366",
            "acetic acid",
            ["acetic acid"],  # synonym identical to the preferred label
            "CC(=O)O",
        ),
    ]
    store = KcpStore()
    for iri, label, synonyms, smiles in rows:
        store.add_triple(
            iri,
            "http://www.w3.org/2000/01/rdf-schema#label",
            (label, None, None),
            GRAPH_ABOX,
        )
        for syn in synonyms:
            store.add_triple(
                iri,
                "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym",
                (syn, None, None),
                GRAPH_ABOX,
            )
        store.add_triple(
            iri,
            "https://w3id.org/chemrof/smiles_string",
            (smiles, None, None),
            GRAPH_ABOX,
        )
    clear_search_caches()
    return store


def test_hits_carry_synonyms_and_smiles() -> None:
    store = _conjugate_store()
    result = semantic_search(store, "ciprofloxacin", k=5)
    assert result["ok"] is True
    hit = result["data"][0]
    assert hit["iri"] == "http://purl.obolibrary.org/obo/CHEBI_100241"
    assert hit["label"] == "ciprofloxacin"
    assert hit["synonyms"] == ["1-cyclopropyl-6-fluoro-4-oxo-7-(piperazin-1-yl)quinoline-3-carboxylic acid"]
    assert hit["smiles"] == ["O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O"]


def test_synonym_equal_to_label_is_not_echoed() -> None:
    store = _conjugate_store()
    result = semantic_search(store, "acetic acid", k=5)
    assert result["ok"] is True
    hit = result["data"][0]
    assert hit["label"] == "acetic acid"
    assert "synonyms" not in hit
    assert hit["smiles"] == ["CC(=O)O"]


def test_entity_without_synonyms_or_smiles_omits_keys(store: KcpStore) -> None:
    result = semantic_search(store, "benzene", k=3)
    assert result["ok"] is True
    hit = result["data"][0]
    assert hit["label"] == "benzene"
    assert "synonyms" not in hit
    assert "smiles" not in hit


def test_payload_caps_bound_token_cost() -> None:
    from kcp.store import GRAPH_ABOX, KcpStore
    from kcp.tools.search import (
        MAX_SMILES_PER_HIT,
        MAX_SYNONYMS_PER_HIT,
        clear_search_caches,
    )

    iri = "http://purl.obolibrary.org/obo/CHEBI_16189"
    store = KcpStore()
    store.add_triple(
        iri,
        "http://www.w3.org/2000/01/rdf-schema#label",
        ("sulfate", None, None),
        GRAPH_ABOX,
    )
    for syn in ("tetraoxidosulfate(2-)", "tetraoxosulfate(2-)", "tetraoxosulfate(VI)", "sulphate"):
        store.add_triple(
            iri,
            "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym",
            (syn, None, None),
            GRAPH_ABOX,
        )
    for smi in ("O=S(=O)([O-])[O-]", "[O-]S(=O)(=O)[O-]", "S(=O)(=O)([O-])[O-]"):
        store.add_triple(
            iri,
            "https://w3id.org/chemrof/smiles_string",
            (smi, None, None),
            GRAPH_ABOX,
        )
    clear_search_caches()

    hit = semantic_search(store, "sulfate", k=1)["data"][0]
    assert len(hit["synonyms"]) == MAX_SYNONYMS_PER_HIT
    assert len(hit["smiles"]) == MAX_SMILES_PER_HIT


def test_synonym_order_is_deterministic() -> None:
    from kcp.tools.search import clear_search_caches

    store = _conjugate_store()
    first = semantic_search(store, "ciprofloxacin", k=5)["data"]
    clear_search_caches()
    second = semantic_search(store, "ciprofloxacin", k=5)["data"]
    assert first == second
