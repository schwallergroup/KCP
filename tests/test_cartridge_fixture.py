"""mini-test cartridge fixture parses with expected counts."""

from __future__ import annotations

from pathlib import Path

import rdflib
from rdflib.namespace import OWL, RDF


def test_mini_test_layout(mini_test_path: Path) -> None:
    assert (mini_test_path / "manifest.json").is_file()
    assert (mini_test_path / "ontology" / "tbox.owl").is_file()
    assert (mini_test_path / "ontology" / "abox.ttl").is_file()
    assert (mini_test_path / "shapes" / "constraints.shacl.ttl").is_file()
    assert (mini_test_path / "summary.md").is_file()
    assert (mini_test_path / "workspace").is_dir()
    assert (mini_test_path / "representations" / "schemas.json").is_file()


def test_mini_test_triple_counts(mini_test_path: Path) -> None:
    tbox = rdflib.Graph()
    tbox.parse(mini_test_path / "ontology" / "tbox.owl", format="turtle")
    abox = rdflib.Graph()
    abox.parse(mini_test_path / "ontology" / "abox.ttl", format="turtle")
    shapes = rdflib.Graph()
    shapes.parse(mini_test_path / "shapes" / "constraints.shacl.ttl", format="turtle")

    classes = list(tbox.subjects(RDF.type, OWL.Class))
    assert len(classes) == 10

    # Named individuals: subjects that are typed as something other than owl:Ontology/Class/Property
    skip_types = {
        OWL.Ontology,
        OWL.Class,
        OWL.ObjectProperty,
        OWL.DatatypeProperty,
        OWL.AnnotationProperty,
    }
    individuals: set[rdflib.term.Node] = set()
    for s, _, o in abox.triples((None, RDF.type, None)):
        if o not in skip_types and isinstance(s, rdflib.URIRef):
            individuals.add(s)
    assert len(individuals) == 20

    smiles_prop = rdflib.URIRef("https://kcp.dev/mini-test#smiles")
    smiles_count = len(list(abox.subject_objects(smiles_prop)))
    assert smiles_count == 4

    sh_ns = rdflib.Namespace("http://www.w3.org/ns/shacl#")
    shapes_nodes = list(shapes.subjects(RDF.type, sh_ns.NodeShape))
    assert len(shapes_nodes) == 1

    assert len(tbox) > 0
    assert len(abox) > 0
