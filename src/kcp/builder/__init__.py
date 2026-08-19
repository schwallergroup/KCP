"""Knowledge cartridge builder (A-B1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from kcp import __version__
from kcp.eval.scoring import canonicalize_smiles

CHEBI = Namespace("http://purl.obolibrary.org/obo/")
OBO = CHEBI
RDFS_SC = RDFS.subClassOf

# Default object properties for one-hop expansion.
DEFAULT_EXPAND_PREDICATES = (
    str(CHEBI["RO_0000087"]),  # has role (when present)
    "http://purl.obolibrary.org/obo/chebi#has_role",
    "http://purl.obolibrary.org/obo/chebi#is_conjugate_acid_of",
    "http://purl.obolibrary.org/obo/chebi#is_conjugate_base_of",
)


@dataclass
class BuildReport:
    class_count: int = 0
    individual_count: int = 0
    smiles_total: int = 0
    smiles_valid: int = 0
    smiles_invalid: int = 0
    axiom_counts: dict[str, int] = field(default_factory=dict)
    consistent: bool | None = None
    duration_s: float = 0.0
    messages: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "class_count": self.class_count,
            "individual_count": self.individual_count,
            "smiles_total": self.smiles_total,
            "smiles_valid": self.smiles_valid,
            "smiles_invalid": self.smiles_invalid,
            "axiom_counts": self.axiom_counts,
            "consistent": self.consistent,
            "duration_s": self.duration_s,
            "messages": self.messages,
        }


def parse_seeds(path: str | Path) -> list[str]:
    """Parse seed IRIs or CHEBI:/RXNO: tokens, one per line."""
    seeds: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("http://") or line.startswith("https://"):
            seeds.append(line)
        elif ":" in line and not line.startswith("http"):
            prefix, local = line.split(":", 1)
            seeds.append(f"http://purl.obolibrary.org/obo/{prefix.upper()}_{local}")
        elif "_" in line and line.upper().startswith(("CHEBI_", "RXNO_", "MOP_")):
            seeds.append(f"http://purl.obolibrary.org/obo/{line}")
        else:
            seeds.append(line)
    return seeds


def _parents(g: Graph, node: URIRef) -> list[URIRef]:
    out: list[URIRef] = []
    for obj in g.objects(node, RDFS_SC):
        if isinstance(obj, URIRef):
            out.append(obj)
    return out


def _children(g: Graph, node: URIRef) -> list[URIRef]:
    out: list[URIRef] = []
    for subj in g.subjects(RDFS_SC, node):
        if isinstance(subj, URIRef):
            out.append(subj)
    return out


def seed_closure(
    g: Graph,
    seeds: list[str],
    *,
    expand_predicates: list[str] | None = None,
    max_classes: int = 5000,
) -> set[URIRef]:
    """
    Closure for branch seeds:

    1. **All seeds first** (never dropped by the cap).
    2. Descendants under each seed via ``rdfs:subClassOf`` (capped).
    3. Ancestors of everything kept (path to owl:Thing / top).
    4. One-hop via configured object properties + typed individuals.
    """
    preds = [URIRef(p) for p in (expand_predicates or list(DEFAULT_EXPAND_PREDICATES))]
    seed_nodes = [URIRef(s) for s in seeds]
    keep: set[URIRef] = set()

    # Phase 0: every seed is mandatory, even if max_classes is small.
    for node in seed_nodes:
        keep.add(node)

    # Phase 1: BFS descendants from seeds until max_classes.
    q: deque[URIRef] = deque(seed_nodes)
    seen_desc: set[URIRef] = set(seed_nodes)
    while q and len(keep) < max_classes:
        node = q.popleft()
        for child in _children(g, node):
            if child in seen_desc:
                continue
            seen_desc.add(child)
            if len(keep) >= max_classes:
                break
            keep.add(child)
            q.append(child)

    # Phase 2: ancestors of kept nodes (do not count against the soft cap hard).
    anc_q: deque[URIRef] = deque(keep)
    seen_anc: set[URIRef] = set(keep)
    while anc_q:
        node = anc_q.popleft()
        for parent in _parents(g, node):
            if parent not in seen_anc:
                seen_anc.add(parent)
                keep.add(parent)
                anc_q.append(parent)

    # Phase 3: one-hop expand + instances (respect hard max slightly above cap).
    hard_max = max(max_classes * 2, max_classes + 500)
    expand_q: deque[URIRef] = deque(keep)
    seen_exp = set(keep)
    while expand_q and len(keep) < hard_max:
        node = expand_q.popleft()
        for pred in preds:
            for obj in g.objects(node, pred):
                if isinstance(obj, URIRef) and obj not in seen_exp:
                    seen_exp.add(obj)
                    keep.add(obj)
                    expand_q.append(obj)
            for subj in g.subjects(pred, node):
                if isinstance(subj, URIRef) and subj not in seen_exp:
                    seen_exp.add(subj)
                    keep.add(subj)
                    expand_q.append(subj)
        for inst in g.subjects(RDF.type, node):
            if isinstance(inst, URIRef) and inst not in seen_exp:
                seen_exp.add(inst)
                keep.add(inst)
                expand_q.append(inst)
    return keep


def _is_tbox_triple(s: Any, p: Any, o: Any) -> bool:
    if p in (RDF.type,) and o in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, RDFS.Class):
        return True
    if p in (RDFS_SC, OWL.equivalentClass, OWL.disjointWith, RDFS.domain, RDFS.range, OWL.inverseOf):
        return True
    if isinstance(s, URIRef) and (str(s).startswith(str(OWL)) or str(s).startswith(str(RDF))):
        return True
    return False


def split_graphs(src: Graph, keep: set[URIRef]) -> tuple[Graph, Graph]:
    """
    Partition triples into tbox/abox.

    Only triples whose **subject** is in the seed closure (or a core OWL/RDFS
    schema IRI) are kept. This prevents pulling in the entire ChEBI subclass
    fan-in when an ancestor is retained.
    """
    tbox = Graph()
    abox = Graph()
    schema_prefixes = (str(OWL), str(RDF), str(RDFS), str(XSD))

    def _schema_subject(s: Any) -> bool:
        return isinstance(s, URIRef) and str(s).startswith(schema_prefixes)

    for s, p, o in src:
        if isinstance(s, URIRef):
            if s not in keep and not _schema_subject(s):
                continue
        else:
            # Drop blank-node subjects (restriction axioms) for cartridge scale.
            continue
        # Drop object blank nodes on subclass axioms — keep named hierarchy only.
        if p in (RDFS_SC, OWL.equivalentClass, OWL.disjointWith) and not isinstance(
            o, URIRef
        ):
            continue
        if isinstance(o, URIRef) and o not in keep and not str(o).startswith(
            schema_prefixes
        ):
            # Allow outgoing edges to non-kept named entities only for expand
            # properties already selected via closure; otherwise skip.
            if p in (RDFS_SC, OWL.equivalentClass, RDF.type, RDFS.label, RDFS.comment):
                if p is RDFS_SC and o not in keep and not str(o).startswith(schema_prefixes):
                    continue
            elif "smiles" not in str(p).lower() and "inchi" not in str(p).lower():
                # Keep data literals and in-keep object links only.
                if not isinstance(o, Literal) and o not in keep:
                    continue

        if _is_tbox_triple(s, p, o) or p in (RDFS_SC, OWL.equivalentClass, OWL.disjointWith):
            tbox.add((s, p, o))
        elif p in (RDFS.label, RDFS.comment):
            # Class / seed labels must live in tbox so CQ label lookups work
            # even when OWL typing triples are incomplete after split.
            tbox.add((s, p, o))
        elif p == RDF.type and o in (OWL.Class, RDFS.Class, OWL.NamedIndividual):
            tbox.add((s, p, o))
        else:
            abox.add((s, p, o))
    return tbox, abox


def _smiles_predicates() -> list[URIRef]:
    return [
        URIRef("http://purl.obolibrary.org/obo/chebi/smiles"),
        URIRef("http://purl.obolibrary.org/obo/chebi#smiles"),
        CHEBI["CHEBI_smiles"],
        URIRef("https://w3id.org/chemrof/smiles_string"),
        URIRef("http://www.w3.org/2002/07/owl#smiles"),
    ]


def validate_smiles_in_graph(g: Graph) -> tuple[int, int, int, Graph]:
    """Return total, valid, invalid counts and a cleaned graph (invalid dropped)."""
    cleaned = Graph()
    for t in g:
        cleaned.add(t)
    total = valid = invalid = 0
    known = set(_smiles_predicates())
    for s, p, o in list(g):
        if not isinstance(o, Literal):
            continue
        pred = str(p).lower()
        if p not in known and "smiles" not in pred:
            continue
        total += 1
        if canonicalize_smiles(str(o)) is None:
            invalid += 1
            cleaned.remove((s, p, o))
        else:
            valid += 1
    return total, valid, invalid, cleaned


def write_shapes(out: Path) -> None:
    out.write_text(
        """@prefix sh:   <http://www.w3.org/ns/shacl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .

[] a sh:NodeShape ;
    sh:targetClass owl:Class ;
    sh:property [
        sh:path rdfs:label ;
        sh:datatype <http://www.w3.org/2001/XMLSchema#string> ;
        sh:message "Classes should have an rdfs:label when present." ;
    ] .
""",
        encoding="utf-8",
    )


def build_cartridge(
    source: str | Path,
    seeds_path: str | Path,
    out_dir: str | Path,
    *,
    cartridge_id: str = "chebi-core",
    domain: str = "biomedical",
    max_classes: int = 2000,
    expand_predicates: list[str] | None = None,
    check_consistency: bool = True,
) -> BuildReport:
    t0 = time.perf_counter()
    report = BuildReport()
    src_path = Path(source)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ontology").mkdir(exist_ok=True)
    (out / "representations").mkdir(exist_ok=True)
    (out / "shapes").mkdir(exist_ok=True)
    (out / "index").mkdir(exist_ok=True)
    (out / "workspace").mkdir(exist_ok=True)

    seeds = parse_seeds(seeds_path)
    if not seeds:
        raise ValueError("no seeds provided")

    g = Graph()
    # rdflib auto-detects format for .owl/.rdf/.ttl
    g.parse(str(src_path))

    keep = seed_closure(
        g, seeds, expand_predicates=expand_predicates, max_classes=max_classes
    )
    report.messages.append(f"closure_size={len(keep)} max_classes={max_classes}")
    tbox, abox = split_graphs(g, keep)
    total, valid, invalid, abox = validate_smiles_in_graph(abox)
    report.smiles_total = total
    report.smiles_valid = valid
    report.smiles_invalid = invalid
    if invalid:
        report.messages.append(f"dropped {invalid} invalid SMILES literals")

    tbox_path = out / "ontology" / "tbox.owl"
    abox_path = out / "ontology" / "abox.ttl"
    # Cartridges load via Oxigraph as Turtle regardless of the .owl suffix
    # (matches chebi-mini / mini-test convention).
    tbox.serialize(destination=str(tbox_path), format="turtle")
    abox.serialize(destination=str(abox_path), format="turtle")

    # Seeds must remain queryable by label (cc_cq02-style regressions).
    missing_seed_labels: list[str] = []
    for seed in seeds:
        sref = URIRef(seed)
        if not list(tbox.objects(sref, RDFS.label)) and not list(
            abox.objects(sref, RDFS.label)
        ):
            # Only flag seeds that exist as subjects in the output.
            if list(tbox.predicate_objects(sref)) or list(abox.predicate_objects(sref)):
                missing_seed_labels.append(seed)
            else:
                report.messages.append(f"seed_absent_from_output: {seed}")
    if missing_seed_labels:
        raise RuntimeError(
            "builder dropped rdfs:label for seed entities: "
            + ", ".join(missing_seed_labels[:8])
        )

    classes = {
        s
        for s in keep
        if (s, RDF.type, OWL.Class) in g or (s, RDF.type, RDFS.Class) in g
    }
    if not classes:
        classes = {
            s
            for s in keep
            if any(
                str(s).startswith(f"http://purl.obolibrary.org/obo/{pfx}_")
                for pfx in ("CHEBI", "RXNO", "MOP")
            )
        }
    report.class_count = len(classes)
    report.individual_count = len(keep) - len(classes)
    report.axiom_counts = {
        "subclassof": sum(1 for _ in tbox.triples((None, RDFS_SC, None))),
        "labels": sum(1 for _ in tbox.triples((None, RDFS.label, None)))
        + sum(1 for _ in abox.triples((None, RDFS.label, None))),
    }

    has_smiles = report.smiles_total > 0
    if has_smiles:
        # Prefer the chemrof predicate actually present in modern ChEBI exports.
        smiles_prop = "https://w3id.org/chemrof/smiles_string"
        schemas = {
            "SMILES": {
                "validator": "rdkit.canonicalize",
                "property": smiles_prop,
            },
            "InChI": {
                "validator": "rdkit.inchi",
                "property": "https://w3id.org/chemrof/inchi_string",
            },
            "InChIKey": {
                "validator": "rdkit.inchikey",
                "property": "https://w3id.org/chemrof/inchi_key_string",
            },
        }
        representations = [
            {
                "name": "SMILES",
                "validator": "rdkit.canonicalize",
                "property": smiles_prop,
            }
        ]
        data_properties = [{"iri": smiles_prop, "datatype": "xsd:string"}]
    else:
        schemas = {
            "LABEL": {
                "validator": "identity",
                "property": "rdfs:label",
                "note": "No SMILES in source; label is the primary representation",
            }
        }
        representations = [
            {"name": "LABEL", "validator": "identity", "property": "rdfs:label"}
        ]
        data_properties = []
        report.messages.append("no SMILES in source; using label representation")

    (out / "representations" / "schemas.json").write_text(
        json.dumps(schemas, indent=2) + "\n", encoding="utf-8"
    )
    write_shapes(out / "shapes" / "constraints.shacl.ttl")

    # Minimal retrieval index placeholder (embeddings filled at runtime / A-E5).
    id_map = {
        str(c): hashlib.sha256(str(c).encode()).hexdigest()
        for c in sorted(classes, key=str)[:500]
    }
    (out / "index" / "id_map.json").write_text(
        json.dumps(id_map, indent=2) + "\n", encoding="utf-8"
    )
    (out / "index" / "embeddings.json").write_text("{}\n", encoding="utf-8")

    ns_base = "http://purl.obolibrary.org/obo/"
    attribution = (
        "RXNO (https://github.com/rsc-ontologies/rxno) CC-BY-4.0"
        if "rxno" in cartridge_id.lower()
        else "ChEBI (https://www.ebi.ac.uk/chebi/) CC-BY-4.0"
    )
    manifest = {
        "id": cartridge_id,
        "version": "0.1.0",
        "domain": domain,
        "name": f"{cartridge_id} (builder)",
        "description": (
            f"Built from {src_path.name} with {len(seeds)} seeds, cap {max_classes}."
        ),
        "namespaces": {
            "obo": ns_base,
            "kcp": "https://kcp.dev/schema#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "owl": "http://www.w3.org/2002/07/owl#",
        },
        "vocabulary": {
            "class_count": report.class_count,
            "key_classes": [str(s).rsplit("/", 1)[-1] for s in list(seeds)[:8]],
            "object_properties": [{"iri": "rdfs:subClassOf"}],
            "data_properties": data_properties,
        },
        "reasoning": {
            "owl_profile": "EL",
            "reasoners": ["ELK", "HermiT"],
            "capabilities": ["consistency", "subsumption"],
            "materialize_on_load": False,
        },
        "representations": representations,
        "retrieval": {
            "vector_index": True,
            "embedding_model": None,
            "indexed_fields": ["rdfs:label"],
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
            "source": str(src_path.name),
            "license": "CC-BY-4.0",
            "built_by": f"kcp-builder {__version__}",
            "seeds": seeds,
            "max_classes": max_classes,
            "closure_rules": {
                "ancestors": "rdfs:subClassOf+",
                "one_hop": expand_predicates or list(DEFAULT_EXPAND_PREDICATES),
            },
            "attribution": attribution,
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    summary = (
        f"# {cartridge_id}\n\n"
        f"- Classes: {report.class_count}\n"
        f"- Closure entities: {len(keep)}\n"
        f"- SMILES: {report.smiles_valid}/{report.smiles_total} valid "
        f"({report.smiles_invalid} dropped)\n"
        f"- SubClassOf axioms: {report.axiom_counts.get('subclassof', 0)}\n"
        f"- Source: {src_path.name} (CC-BY-4.0)\n"
    )
    (out / "summary.md").write_text(summary, encoding="utf-8")

    if check_consistency:
        try:
            from kcp.manifest import load_cartridge
            from kcp.store import KcpStore
            from kcp.tools.reason import reason as run_reason

            cart = load_cartridge(out)
            store = KcpStore.from_cartridge(cart)
            result = run_reason(store, cart, "check_consistency", {})
            if not result.get("ok"):
                report.consistent = False
                report.messages.append(f"consistency_tool_error: {result}")
            else:
                consistent = bool((result.get("data") or {}).get("consistent"))
                report.consistent = consistent
                if not consistent:
                    raise RuntimeError(
                        f"cartridge inconsistent: {result.get('data') or result}"
                    )
        except Exception as exc:  # noqa: BLE001
            report.messages.append(f"consistency_check: {exc}")
            if report.consistent is None:
                report.consistent = False
            if "inconsistent" in str(exc).lower():
                raise

    report.duration_s = time.perf_counter() - t0
    (out / "build_report.json").write_text(
        json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return report


def package_cartridge(cartridge_id: str, *, out_dir: str | Path | None = None) -> Path:
    """Zip a cartridge directory and write SHA256SUMS alongside it."""
    import zipfile

    from kcp.eval.paths import REPO_ROOT, cartridge_path

    src = Path(cartridge_path(cartridge_id))
    if not (src / "manifest.json").is_file():
        raise FileNotFoundError(f"cartridge not found: {src}")
    dest_root = Path(out_dir) if out_dir else REPO_ROOT / "dist"
    dest_root.mkdir(parents=True, exist_ok=True)
    zip_path = dest_root / f"{cartridge_id}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=str(path.relative_to(src.parent)))
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sums = dest_root / "SHA256SUMS"
    line = f"{digest}  {zip_path.name}"
    existing = sums.read_text(encoding="utf-8") if sums.is_file() else ""
    lines = [
        ln for ln in existing.splitlines() if ln.strip() and not ln.endswith(f"  {zip_path.name}")
    ]
    lines.append(line)
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return zip_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="KCP cartridge builder")
    parser.add_argument("--version", action="version", version=f"kcp-builder {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="Build a cartridge from an OWL source + seeds")
    p.add_argument("--source", required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--id", default="chebi-core")
    p.add_argument("--domain", default="biomedical")
    p.add_argument("--max-classes", type=int, default=2000)
    p.add_argument(
        "--skip-consistency",
        action="store_true",
        help="Skip OWL consistency gate (fixtures only)",
    )
    pk = sub.add_parser("package", help="Zip a cartridge + SHA256SUMS (B-P1)")
    pk.add_argument("--cartridge", required=True)
    pk.add_argument("--out", default=None, help="Output directory (default: dist/)")
    pr = sub.add_parser(
        "from-rxclass",
        help="Materialize rxclass-core from ReactionClassifier JSON",
    )
    pr.add_argument("--taxonomy", required=True)
    pr.add_argument("--templates", required=True)
    pr.add_argument(
        "--granularity",
        action="append",
        default=[],
        help="Granularity examples JSON (repeatable)",
    )
    pr.add_argument("--out", required=True)
    pr.add_argument("--id", default="rxclass-core")
    pr.add_argument(
        "--check-consistency",
        action="store_true",
        help="Run HermiT (slow on the full 14k-class tree)",
    )
    pr.add_argument(
        "--skip-consistency",
        action="store_true",
        help="Skip OWL consistency (default for from-rxclass)",
    )
    args = parser.parse_args(argv)
    if args.cmd == "build":
        report = build_cartridge(
            args.source,
            args.seeds,
            args.out,
            cartridge_id=args.id,
            domain=args.domain,
            max_classes=args.max_classes,
            check_consistency=not args.skip_consistency,
        )
        print(json.dumps(report.as_dict(), indent=2))
        return
    if args.cmd == "package":
        path = package_cartridge(args.cartridge, out_dir=args.out)
        print(json.dumps({"zip": str(path)}, indent=2))
        return
    if args.cmd == "from-rxclass":
        from kcp.builder.rxclass import build_rxclass_cartridge, default_granularity_paths

        gran = list(args.granularity) or [str(p) for p in default_granularity_paths(args.taxonomy)]
        report = build_rxclass_cartridge(
            args.taxonomy,
            args.templates,
            args.out,
            granularity_paths=gran,
            cartridge_id=args.id,
            check_consistency=bool(args.check_consistency) and not args.skip_consistency,
        )
        print(json.dumps(report.as_dict(), indent=2))
        return
    raise SystemExit(f"unknown command {args.cmd}")


if __name__ == "__main__":
    main()
