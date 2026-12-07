"""Rebuild chebi-acidbase from data/chebi.owl for the crossmodal sample.

Stream-parses ChEBI (same extractor as build_acidbase_dual_dataset.py) and
writes direct triples only: preferred label, IUPAC exact synonym, SMILES,
and flattened RO_0018033/34 conjugate partners. Seeds are every input_iri
and answer_iri in evals/tasks/acidbase/crossmodal_sample_ids.json; conjugate
partners of those seeds are included so partner IRIs are also queryable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from kcp.datasets.acidbase_dual import parse_owl
from kcp.paths import REPO_ROOT

DEFAULT_OWL = REPO_ROOT / "data" / "chebi.owl"
DEFAULT_DUAL = REPO_ROOT / "data" / "acidbase_dual.jsonl"
DEFAULT_IDS = REPO_ROOT / "evals" / "tasks" / "acidbase" / "crossmodal_sample_ids.json"
CART_DIR = REPO_ROOT / "cartridges" / "chebi-acidbase"

OBO = Namespace("http://purl.obolibrary.org/obo/")
OBOINOWL = Namespace("http://www.geneontology.org/formats/oboInOwl#")
CHEMROF = Namespace("https://w3id.org/chemrof/")
SMILES_PROP = URIRef("https://w3id.org/chemrof/smiles_string")
RO_BASE_OF = "http://purl.obolibrary.org/obo/RO_0018033"
RO_ACID_OF = "http://purl.obolibrary.org/obo/RO_0018034"

PREFERRED_KEYS = (
    "http://purl.obolibrary.org/obo/CHEBI_15366",  # acetic acid
    "http://purl.obolibrary.org/obo/CHEBI_30089",  # acetate
    "http://purl.obolibrary.org/obo/CHEBI_16134",  # ammonia
    "http://purl.obolibrary.org/obo/CHEBI_15377",  # water
)


def load_seed_iris(ids_path: Path, dual_path: Path) -> set[str]:
    spec = json.loads(ids_path.read_text(encoding="utf-8"))
    wanted = set(spec["ids"])
    seeds: set[str] = set()
    found: set[str] = set()
    for line in dual_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        row = json.loads(text)
        if row.get("id") not in wanted:
            continue
        found.add(row["id"])
        seeds.add(row["input_iri"])
        seeds.add(row["answer_iri"])
    missing = sorted(wanted - found)
    if missing:
        raise SystemExit(f"sample ids not in dual dataset: {missing[:8]}")
    return seeds


def expand_keep(seeds: set[str], entities: dict) -> set[str]:
    keep = set(seeds)
    for iri in list(seeds):
        ent = entities.get(iri)
        if ent is None:
            continue
        for _prop, partner in ent.conjugates:
            keep.add(partner)
    return keep


def _bind(g: Graph) -> None:
    g.bind("obo", OBO)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)
    g.bind("oboInOwl", OBOINOWL)
    g.bind("chemrof", CHEMROF)


def build_graphs(entities: dict, keep: set[str]) -> tuple[Graph, Graph, dict[str, int]]:
    tbox = Graph()
    abox = Graph()
    _bind(tbox)
    _bind(abox)

    tbox.add((URIRef(RO_BASE_OF), RDF.type, OWL.ObjectProperty))
    tbox.add((URIRef(RO_BASE_OF), RDFS.label, Literal("is conjugate base of")))
    tbox.add((URIRef(RO_ACID_OF), RDF.type, OWL.ObjectProperty))
    tbox.add((URIRef(RO_ACID_OF), RDFS.label, Literal("is conjugate acid of")))
    tbox.add((SMILES_PROP, RDF.type, OWL.DatatypeProperty))
    tbox.add((SMILES_PROP, RDFS.label, Literal("SMILES string")))
    tbox.add((OBOINOWL.hasExactSynonym, RDF.type, OWL.AnnotationProperty))
    tbox.add((OBOINOWL.hasExactSynonym, RDFS.label, Literal("has exact synonym")))

    stats = {
        "entities": 0,
        "with_label": 0,
        "with_iupac": 0,
        "with_smiles": 0,
        "conjugate_triples": 0,
        "missing_seed": 0,
    }

    for iri in sorted(keep):
        ent = entities.get(iri)
        if ent is None:
            stats["missing_seed"] += 1
            continue
        subj = URIRef(iri)
        stats["entities"] += 1
        tbox.add((subj, RDF.type, OWL.Class))
        if ent.label:
            tbox.add((subj, RDFS.label, Literal(ent.label)))
            abox.add((subj, RDFS.label, Literal(ent.label)))
            stats["with_label"] += 1
        if ent.iupac_names:
            stats["with_iupac"] += 1
            for name in ent.iupac_names:
                abox.add((subj, OBOINOWL.hasExactSynonym, Literal(name)))
        if ent.smiles:
            abox.add((subj, SMILES_PROP, Literal(ent.smiles)))
            stats["with_smiles"] += 1
        for prop, partner in ent.conjugates:
            if partner not in keep:
                continue
            abox.add((subj, URIRef(prop), URIRef(partner)))
            stats["conjugate_triples"] += 1

    return tbox, abox, stats


def write_manifest(path: Path, keep: set[str], stats: dict[str, int]) -> None:
    keys = [iri.rsplit("/", 1)[-1] for iri in PREFERRED_KEYS if iri in keep]
    extra = [
        iri.rsplit("/", 1)[-1]
        for iri in sorted(keep)
        if iri.rsplit("/", 1)[-1].startswith("CHEBI_") and iri.rsplit("/", 1)[-1] not in keys
    ]
    key_classes = (keys + extra)[:8]
    manifest = {
        "id": "chebi-acidbase",
        "version": "0.2.0",
        "domain": "biomedical",
        "name": "chebi-acidbase (IUPAC + SMILES conjugates)",
        "description": (
            "Acid-base conjugate cartridge from chebi.owl for the crossmodal "
            "sample: preferred labels, IUPAC exact synonyms, SMILES, and "
            "flattened RO_0018033/34 triples."
        ),
        "namespaces": {
            "chebi": "http://purl.obolibrary.org/obo/",
            "obo": "http://purl.obolibrary.org/obo/",
            "oboInOwl": "http://www.geneontology.org/formats/oboInOwl#",
            "chemrof": "https://w3id.org/chemrof/",
            "kcp": "https://kcp.dev/schema#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "owl": "http://www.w3.org/2002/07/owl#",
        },
        "vocabulary": {
            "class_count": stats["entities"],
            "key_classes": key_classes,
            "object_properties": [
                {"iri": RO_ACID_OF},
                {"iri": RO_BASE_OF},
            ],
            "data_properties": [
                {"iri": str(SMILES_PROP), "datatype": "xsd:string"},
                {"iri": str(OBOINOWL.hasExactSynonym), "datatype": "xsd:string"},
            ],
        },
        "reasoning": {
            "owl_profile": "EL",
            "reasoners": ["HermiT"],
            "capabilities": ["consistency", "subsumption"],
            "materialize_on_load": False,
        },
        # Every hasExactSynonym written above comes from `ent.iupac_names`, so
        # the property really is the cartridge's IUPAC representation. Without
        # declaring it, a model asked for an IUPAC name has no way to find one
        # and falls back to rdfs:label, which is the trivial name.
        "representations": [
            {
                "name": "SMILES",
                "validator": "rdkit.canonicalize",
                "property": str(SMILES_PROP),
            },
            {
                "name": "IUPAC_NAME",
                "validator": "identity",
                "property": str(OBOINOWL.hasExactSynonym),
            },
        ],
        "retrieval": {
            "vector_index": True,
            "embedding_model": None,
            "indexed_fields": [
                "rdfs:label",
                "oboInOwl:hasExactSynonym",
                "chemrof:smiles_string",
            ],
        },
        "knowledge_building_contract": {
            "writable": True,
            "target_graph_pattern": "kcp:authored/{session_id}",
            "allowed_predicates": [
                "kcp:hasNote",
                "kcp:relatedTo",
                "rdf:type",
                "rdfs:label",
            ],
            "forbidden": ["rdfs:subClassOf", "owl:equivalentClass"],
            "validation_pipeline": ["shacl", "owl_consistency"],
            "provenance_required": True,
            "min_confidence_to_query": 0.0,
        },
        "summary_ref": "summary.md",
        "provenance": {
            "source": "data/chebi.owl",
            "license": "CC-BY-4.0",
            "built_by": "scripts/rebuild_chebi_acidbase_cartridge.py",
        },
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def write_summary(path: Path, stats: dict[str, int], n_seeds: int) -> None:
    path.write_text(
        "# chebi-acidbase\n\n"
        "Acid–base conjugate cartridge rebuilt from **full** `data/chebi.owl` "
        "for the crossmodal sample. Direct triples only (no OWL restrictions).\n\n"
        f"- Seed IRIs (sample input + answer): {n_seeds}\n"
        f"- Entities kept (seeds + conjugate partners): {stats['entities']}\n"
        f"- With preferred `rdfs:label`: {stats['with_label']}\n"
        f"- With IUPAC `oboInOwl:hasExactSynonym`: {stats['with_iupac']}\n"
        f"- With `chemrof:smiles_string`: {stats['with_smiles']}\n"
        f"- Flattened conjugate triples (RO_0018033/34): {stats['conjugate_triples']}\n"
        f"- Missing from OWL: {stats['missing_seed']}\n"
        "- Indexed fields: preferred label, IUPAC synonym, SMILES\n"
        "- Sources: ChEBI CC-BY-4.0\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--owl", type=Path, default=DEFAULT_OWL)
    ap.add_argument("--dual", type=Path, default=DEFAULT_DUAL)
    ap.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    ap.add_argument("--out", type=Path, default=CART_DIR)
    args = ap.parse_args()

    if not args.owl.is_file():
        print(f"OWL not found: {args.owl}", file=sys.stderr)
        return 1

    seeds = load_seed_iris(args.ids, args.dual)
    print(f"Seeds: {len(seeds)} IRIs from {args.ids.name}", flush=True)
    print(f"Parsing {args.owl} ...", flush=True)
    entities = parse_owl(args.owl)
    keep = expand_keep(seeds, entities)
    print(f"Keep set: {len(keep)} (seeds + one-hop conjugate partners)", flush=True)

    tbox, abox, stats = build_graphs(entities, keep)
    ont = args.out / "ontology"
    ont.mkdir(parents=True, exist_ok=True)
    tbox.serialize(destination=str(ont / "tbox.owl"), format="turtle")
    abox.serialize(destination=str(ont / "abox.ttl"), format="turtle")
    write_manifest(args.out / "manifest.json", keep, stats)
    write_summary(args.out / "summary.md", stats, n_seeds=len(seeds))

    print(f"wrote {ont / 'abox.ttl'} and {ont / 'tbox.owl'}")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
