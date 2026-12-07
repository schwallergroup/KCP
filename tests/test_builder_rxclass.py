"""Builder tests for ReactionClassifier → rxclass-core materializer."""

from __future__ import annotations

import json
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS

from kcp.builder.rxclass import (
    HAS_FG,
    HAS_MECH,
    RXCLASS_NS,
    SMIRKS,
    build_rxclass_cartridge,
    code_to_iri,
    is_dropped_label,
    parse_functional_groups,
)
from kcp.manifest import load_cartridge

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rxclass"


def test_parse_functional_groups_tier4() -> None:
    groups = parse_functional_groups(
        "Electron-Deficient Heteroaryl Sulfoxide + Secondary Amine",
        parts=4,
    )
    assert groups == [
        "Electron-Deficient Heteroaryl Sulfoxide",
        "Secondary Amine",
    ]
    assert parse_functional_groups("Nucleophilic Aromatic Substitution (SNAr)", parts=3) == []
    assert is_dropped_label("Other")
    assert is_dropped_label("CONFLICT: Foo vs Bar")
    assert not is_dropped_label("Other N-Acylation Reactions")


def test_fixture_build_parent_child_fg_smirks(tmp_path: Path) -> None:
    out = tmp_path / "rxclass-core"
    report = build_rxclass_cartridge(
        FIXTURE / "taxonomy.json",
        FIXTURE / "class_to_templates.json",
        out,
        granularity_paths=[FIXTURE / "granularity_examples.json"],
        cartridge_id="rxclass-core",
        check_consistency=False,
    )
    payload = json.loads((out / "build_report.json").read_text(encoding="utf-8"))
    assert payload["dropped_other"] == 1
    assert payload["dropped_conflict"] == 1
    assert report.class_count == 20

    cart = load_cartridge(out)
    assert cart.manifest.id == "rxclass-core"
    assert cart.manifest.domain == "rxclass"
    reps = {r.name for r in cart.manifest.representations}
    assert reps == {"LABEL", "SMIRKS"}
    assert any(r.validator == "identity" for r in cart.manifest.representations)

    g = Graph()
    g.parse(out / "ontology" / "tbox.owl", format="turtle")
    g.parse(out / "ontology" / "abox.ttl", format="turtle")

    child = URIRef(code_to_iri("1.3.5.80"))
    parent = URIRef(code_to_iri("1.3.5"))
    other = URIRef(code_to_iri("9.9"))
    conflict = URIRef(code_to_iri("9.9.1"))
    assert (child, RDF.type, OWL.Class) in g
    assert (child, RDFS.subClassOf, parent) in g
    assert (other, RDF.type, OWL.Class) not in g
    assert (conflict, RDF.type, OWL.Class) not in g

    fgs = {str(o) for o in g.objects(child, HAS_FG)}
    assert "Electron-Deficient Heteroaryl Sulfoxide" in fgs
    assert "Secondary Amine" in fgs

    mechs = " ".join(str(o) for o in g.objects(child, HAS_MECH))
    assert "Nucleophilic Aromatic Substitution" in mechs or "SNAr" in mechs

    smirks = [str(o) for o in g.objects(child, SMIRKS)]
    assert smirks
    assert any("[c,n;+0:1]" in s for s in smirks)
    assert all("THIS_IS_A_VERY_LONG" not in s for s in smirks)
    codes = {str(o) for o in g.objects(child, RXCLASS_NS.code)}
    assert codes == {"1.3.5.80"}
