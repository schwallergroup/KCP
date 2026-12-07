"""Builder unit tests."""

from __future__ import annotations

import json
from pathlib import Path

from rdflib import Graph, URIRef

from kcp.builder import build_cartridge, parse_seeds, seed_closure
from kcp.manifest import load_cartridge

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "builder_src"


def test_seed_closure_includes_ancestors_excludes_unrelated() -> None:
    g = Graph()
    g.parse(str(FIXTURE / "mini.ttl"))
    seeds = parse_seeds(FIXTURE / "seeds.txt")
    keep = seed_closure(g, seeds, max_classes=100)
    assert URIRef("https://kcp.dev/builder-fixture#acetic") in keep
    assert URIRef("https://kcp.dev/builder-fixture#Acid") in keep
    assert URIRef("https://kcp.dev/builder-fixture#Root") in keep
    assert URIRef("https://kcp.dev/builder-fixture#Unrelated") not in keep


def test_seed_closure_includes_descendants() -> None:
    g = Graph()
    g.parse(str(FIXTURE / "mini.ttl"))
    keep = seed_closure(g, ["https://kcp.dev/builder-fixture#Root"], max_classes=100)
    assert URIRef("https://kcp.dev/builder-fixture#acetic") in keep
    assert URIRef("https://kcp.dev/builder-fixture#Alcohol") in keep
    assert URIRef("https://kcp.dev/builder-fixture#Unrelated") not in keep


def test_builder_writes_manifest_and_drops_invalid_smiles(tmp_path: Path) -> None:
    out = tmp_path / "cart"
    report = build_cartridge(
        FIXTURE / "mini.ttl",
        FIXTURE / "seeds.txt",
        out,
        cartridge_id="builder-fixture",
        max_classes=50,
        check_consistency=False,
    )
    assert report.smiles_invalid >= 1
    assert report.smiles_valid >= 1
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "knowledge_building_contract" in manifest
    cart = load_cartridge(out)
    assert cart.manifest.id == "builder-fixture"
    abox = (out / "ontology" / "abox.ttl").read_text(encoding="utf-8")
    assert "NOT_A_SMILES" not in abox
    assert "CC(=O)O" in abox


def test_manifest_contract_required(tmp_path: Path) -> None:
    out = tmp_path / "cart"
    build_cartridge(
        FIXTURE / "mini.ttl",
        FIXTURE / "seeds.txt",
        out,
        cartridge_id="x",
        check_consistency=False,
    )
    data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert data["knowledge_building_contract"]["writable"] is True
