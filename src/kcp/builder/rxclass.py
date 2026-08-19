"""Materialize a ReactionClassifier dotted-code taxonomy into an RDF cartridge."""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from kcp import __version__
from kcp.builder import BuildReport, write_shapes

RXCLASS_NS = Namespace("https://kcp.dev/rxclass#")
RXCLASS_BASE = "https://kcp.dev/rxclass#"
KCP_NS = Namespace("https://kcp.dev/schema#")

CODE = RXCLASS_NS.code
HAS_FG = RXCLASS_NS.hasFunctionalGroup
HAS_MECH = RXCLASS_NS.hasMechanism
SMIRKS = RXCLASS_NS.smirks

_MECH_HINTS = (
    "nucleophilic aromatic",
    "snar",
    "buchwald-hartwig",
    "sn2",
    "sn1",
    "suzuki",
    "heck",
    "stille",
    "negishi",
    "kumada",
    "sonogashira",
    "ullmann",
    "goldberg",
    "mitsunobu",
    "wittig",
    "grignard",
    "friedel-crafts",
    "friedel crafts",
    "diels-alder",
    "diels alder",
    "chan-lam",
    "chan lam",
)

_GENERAL_CONDITIONS = "general conditions"


def code_to_local(code: str) -> str:
    return "C_" + str(code).replace(".", "_")


def code_to_iri(code: str) -> str:
    return f"{RXCLASS_BASE}{code_to_local(code)}"


def parent_code(code: str) -> str | None:
    parts = str(code).split(".")
    if len(parts) < 2:
        return None
    parent = ".".join(parts[:-1])
    return parent or None


def n_parts(code: str) -> int:
    return len(str(code).split("."))


def is_dropped_label(label: str) -> bool:
    text = (label or "").strip()
    if text == "Other":
        return True
    return text.startswith("CONFLICT")


def strip_cond_prefix(label: str) -> str:
    text = (label or "").strip()
    if text.lower().startswith("cond:"):
        return text[5:].strip()
    return text


def is_mechanism_name(label: str) -> bool:
    text = (label or "").strip()
    if not text or is_dropped_label(text):
        return False
    low = text.lower()
    if low.startswith("cond:"):
        rest = strip_cond_prefix(text).lower()
        return bool(rest) and rest != _GENERAL_CONDITIONS
    return any(h in low for h in _MECH_HINTS)


def parse_functional_groups(label: str, *, parts: int) -> list[str]:
    """Parse reactant groups from a tier-4 ``A + B`` / ``A to B`` name."""
    if parts != 4:
        return []
    text = (label or "").strip()
    if not text or text.lower().startswith("cond:") or is_dropped_label(text):
        return []
    for sep in (" -> ", " → ", "=>"):
        if sep in text:
            text = text.split(sep, 1)[0].strip()
            break
    if " + " in text:
        lower = text.lower()
        idx = lower.rfind(" to ")
        plus = lower.find(" + ")
        if idx != -1 and idx > plus:
            text = text[:idx].strip()
        groups = [g.strip() for g in text.split(" + ") if g.strip()]
        return groups
    if " to " in text.lower():
        groups = [g.strip() for g in _split_to(text) if g.strip()]
        return groups
    return []


def _split_to(text: str) -> list[str]:
    lower = text.lower()
    idx = lower.find(" to ")
    if idx < 0:
        return [text]
    return [text[:idx], text[idx + 4 :]]


def _normalize_mechanism(label: str) -> str | None:
    text = strip_cond_prefix(label)
    if not text or text.lower() == _GENERAL_CONDITIONS:
        return None
    return text


def mechanisms_for(code: str, taxonomy: dict[str, str]) -> list[str]:
    """Own cond:/mechanism name plus mechanism-like ancestor labels (tier 3+)."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(raw: str | None) -> None:
        if not raw:
            return
        if raw in seen:
            return
        seen.add(raw)
        out.append(raw)

    name = taxonomy.get(code) or ""
    if name.lower().startswith("cond:"):
        _add(_normalize_mechanism(name))
    elif is_mechanism_name(name):
        _add(_normalize_mechanism(name))

    parts = str(code).split(".")
    for n in range(len(parts) - 1, 1, -1):
        anc = ".".join(parts[:n])
        aname = taxonomy.get(anc)
        if not aname:
            continue
        if is_mechanism_name(aname):
            _add(_normalize_mechanism(aname))
    return out


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_granularity_smirks(blob: Any) -> list[tuple[str, str]]:
    """Yield ``(code, smirks)`` from a granularity JSON object."""
    rows: list[tuple[str, str]] = []
    buckets = []
    if isinstance(blob, dict):
        buckets = blob.get("buckets") or []
    elif isinstance(blob, list):
        buckets = blob
    for bucket in buckets:
        if not isinstance(bucket, dict):
            continue
        for sub in bucket.get("our_subclasses") or []:
            if not isinstance(sub, dict):
                continue
            code = str(sub.get("code") or "").strip()
            if not code:
                continue
            for pat in sub.get("smirks_patterns") or []:
                text = str(pat).strip()
                if text:
                    rows.append((code, text))
    return rows


def shortest_templates(templates: list[str], n: int = 3) -> list[str]:
    uniq = sorted({str(s) for s in templates if s}, key=lambda s: (len(s), s))
    return uniq[:n]


@dataclass
class RxClassNode:
    code: str
    label: str
    iri: str
    parent: str | None
    functional_groups: list[str] = field(default_factory=list)
    mechanisms: list[str] = field(default_factory=list)
    smirks: list[str] = field(default_factory=list)
    generalised_smirks: list[str] = field(default_factory=list)


def load_rxclass_nodes(
    taxonomy: dict[str, str],
    templates: dict[str, list[str]] | None = None,
    granularity_smirks: list[tuple[str, str]] | None = None,
    *,
    n_exact_smirks: int = 3,
) -> tuple[list[RxClassNode], dict[str, int]]:
    """Build in-memory nodes; drop ``Other`` / ``CONFLICT*`` labels."""
    templates = templates or {}
    gen_map: dict[str, list[str]] = defaultdict(list)
    for code, smirks in granularity_smirks or ():
        if smirks not in gen_map[code]:
            gen_map[code].append(smirks)

    stats = {
        "source_nodes": len(taxonomy),
        "dropped_other": 0,
        "dropped_conflict": 0,
        "kept": 0,
    }
    kept_codes: set[str] = set()
    for code, label in taxonomy.items():
        if is_dropped_label(label):
            if str(label).strip() == "Other":
                stats["dropped_other"] += 1
            else:
                stats["dropped_conflict"] += 1
            continue
        kept_codes.add(str(code))

    nodes: list[RxClassNode] = []
    for code in sorted(kept_codes, key=lambda c: [int(p) if p.isdigit() else p for p in c.split(".")]):
        label = taxonomy[code]
        parent = parent_code(code)
        if parent and parent not in kept_codes:
            parent = None
        exact = shortest_templates(list(templates.get(code) or []), n=n_exact_smirks)
        generalised = list(gen_map.get(code) or [])
        smirks: list[str] = []
        seen: set[str] = set()
        for s in generalised + exact:
            if s not in seen:
                seen.add(s)
                smirks.append(s)
        nodes.append(
            RxClassNode(
                code=str(code),
                label=label,
                iri=code_to_iri(code),
                parent=parent,
                functional_groups=parse_functional_groups(label, parts=n_parts(code)),
                mechanisms=mechanisms_for(str(code), taxonomy),
                smirks=smirks,
                generalised_smirks=generalised,
            )
        )
    stats["kept"] = len(nodes)
    return nodes, stats


def _bind(g: Graph) -> None:
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("rdf", RDF)
    g.bind("xsd", XSD)
    g.bind("rxc", RXCLASS_NS)
    g.bind("kcp", KCP_NS)


def nodes_to_graphs(nodes: list[RxClassNode]) -> tuple[Graph, Graph]:
    tbox = Graph()
    abox = Graph()
    _bind(tbox)
    _bind(abox)

    def _decl(pred: URIRef, label: str) -> None:
        tbox.add((pred, RDF.type, OWL.DatatypeProperty))
        tbox.add((pred, RDFS.label, Literal(label, datatype=XSD.string)))
        tbox.add((pred, RDFS.range, XSD.string))

    _decl(CODE, "dotted class code")
    _decl(HAS_FG, "participating functional group")
    _decl(HAS_MECH, "reaction mechanism")
    _decl(SMIRKS, "SMIRKS pattern")

    by_code = {n.code: n for n in nodes}
    for node in nodes:
        subj = URIRef(node.iri)
        tbox.add((subj, RDF.type, OWL.Class))
        tbox.add((subj, RDFS.label, Literal(node.label, datatype=XSD.string)))
        if node.parent and node.parent in by_code:
            tbox.add((subj, RDFS.subClassOf, URIRef(by_code[node.parent].iri)))
        abox.add((subj, CODE, Literal(node.code, datatype=XSD.string)))
        for fg in node.functional_groups:
            abox.add((subj, HAS_FG, Literal(fg, datatype=XSD.string)))
        for mech in node.mechanisms:
            abox.add((subj, HAS_MECH, Literal(mech, datatype=XSD.string)))
        for smirks in node.smirks:
            abox.add((subj, SMIRKS, Literal(smirks, datatype=XSD.string)))
    return tbox, abox


def _write_cartridge_files(
    out: Path,
    *,
    cartridge_id: str,
    tbox: Graph,
    abox: Graph,
    report: BuildReport,
    source_names: list[str],
    extra: dict[str, Any],
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "ontology").mkdir(exist_ok=True)
    (out / "representations").mkdir(exist_ok=True)
    (out / "shapes").mkdir(exist_ok=True)
    (out / "index").mkdir(exist_ok=True)
    (out / "workspace").mkdir(exist_ok=True)

    tbox_path = out / "ontology" / "tbox.owl"
    abox_path = out / "ontology" / "abox.ttl"
    tbox.serialize(destination=str(tbox_path), format="turtle")
    abox.serialize(destination=str(abox_path), format="turtle")
    write_shapes(out / "shapes" / "constraints.shacl.ttl")

    smirks_prop = str(SMIRKS)
    schemas = {
        "LABEL": {
            "validator": "identity",
            "property": "rdfs:label",
        },
        "SMIRKS": {
            "validator": "identity",
            "property": smirks_prop,
            "note": "Reaction SMARTS/SMIRKS; do not RDKit-canonicalize",
        },
    }
    representations = [
        {"name": "LABEL", "validator": "identity", "property": "rdfs:label"},
        {"name": "SMIRKS", "validator": "identity", "property": smirks_prop},
    ]
    (out / "representations" / "schemas.json").write_text(
        json.dumps(schemas, indent=2) + "\n", encoding="utf-8"
    )

    classes = [s for s in tbox.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)]
    id_map = {
        str(c): hashlib.sha256(str(c).encode()).hexdigest()
        for c in sorted(classes, key=str)
    }
    (out / "index" / "id_map.json").write_text(
        json.dumps(id_map, indent=2) + "\n", encoding="utf-8"
    )
    (out / "index" / "embeddings.json").write_text("{}\n", encoding="utf-8")

    key_classes = [
        "C_1_3",
        "C_1_3_1",
        "C_1_3_5",
        "C_1_3_5_80",
        "C_1_3_1_2",
        "C_2_1_2",
        "C_2_1_2_1",
    ]
    manifest = {
        "id": cartridge_id,
        "version": "0.1.0",
        "domain": "rxclass",
        "name": f"{cartridge_id} (ReactionClassifier taxonomy)",
        "description": (
            "Template/mechanism taxonomy materialized from ReactionClassifier "
            "dotted codes + exact/generalised SMIRKS. Separate from RXNO."
        ),
        "namespaces": {
            "rxc": RXCLASS_BASE,
            "kcp": "https://kcp.dev/schema#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "owl": "http://www.w3.org/2002/07/owl#",
        },
        "vocabulary": {
            "class_count": report.class_count,
            "key_classes": key_classes,
            "object_properties": [{"iri": "rdfs:subClassOf"}],
            "data_properties": [
                {"iri": str(CODE), "datatype": "xsd:string"},
                {"iri": str(HAS_FG), "datatype": "xsd:string"},
                {"iri": str(HAS_MECH), "datatype": "xsd:string"},
                {"iri": smirks_prop, "datatype": "xsd:string"},
            ],
        },
        "reasoning": {
            "owl_profile": "EL",
            "reasoners": ["ELK"],
            "capabilities": ["consistency", "subsumption"],
            "materialize_on_load": False,
            "note": (
                "HermiT skipped on the full 14k-class tree (slow). "
                "Hierarchy is prefix-closed and consistent by construction."
            ),
        },
        "representations": representations,
        "retrieval": {
            "vector_index": True,
            "embedding_model": None,
            "indexed_fields": ["rdfs:label", smirks_prop],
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
            "source": ", ".join(source_names),
            "license": "MIT",
            "built_by": f"kcp-builder {__version__}",
            "attribution": (
                "ReactionClassifier (https://github.com/schwallergroup/ReactionClassifier) "
                "MIT License, Daniel Armstrong / schwallergroup"
            ),
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    summary = (
        f"# {cartridge_id}\n\n"
        f"- Classes: {report.class_count}\n"
        f"- SubClassOf axioms: {report.axiom_counts.get('subclassof', 0)}\n"
        f"- SMIRKS literals: {extra.get('smirks_literals', 0)}\n"
        f"- Classes with functional groups: {extra.get('classes_with_fg', 0)}\n"
        f"- Classes with mechanisms: {extra.get('classes_with_mechanism', 0)}\n"
        f"- Dropped Other: {extra.get('dropped_other', 0)}; "
        f"CONFLICT: {extra.get('dropped_conflict', 0)}\n"
        f"- Source: ReactionClassifier taxonomy + templates (MIT)\n"
        f"- Consistency: {report.consistent!r} "
        f"({extra.get('skip_consistency_reason') or 'checked'})\n"
    )
    (out / "summary.md").write_text(summary, encoding="utf-8")

    payload = report.as_dict()
    payload.update(extra)
    (out / "build_report.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def build_rxclass_cartridge(
    taxonomy_path: str | Path,
    templates_path: str | Path,
    out_dir: str | Path,
    *,
    granularity_paths: list[str | Path] | None = None,
    cartridge_id: str = "rxclass-core",
    check_consistency: bool = False,
    n_exact_smirks: int = 3,
) -> BuildReport:
    """Materialize ``rxclass-core`` from JSON taxonomy + SMIRKS templates."""
    t0 = time.perf_counter()
    report = BuildReport()
    tax_path = Path(taxonomy_path)
    tpl_path = Path(templates_path)
    gran_paths = [Path(p) for p in (granularity_paths or [])]

    taxonomy = load_json(tax_path)
    if not isinstance(taxonomy, dict):
        raise ValueError("taxonomy.json must be an object of code → name")
    templates = load_json(tpl_path)
    if not isinstance(templates, dict):
        raise ValueError("class_to_templates.json must be an object of code → SMIRKS list")

    gran_pairs: list[tuple[str, str]] = []
    for gp in gran_paths:
        gran_pairs.extend(iter_granularity_smirks(load_json(gp)))

    nodes, stats = load_rxclass_nodes(
        {str(k): str(v) for k, v in taxonomy.items()},
        {str(k): list(v) for k, v in templates.items() if isinstance(v, list)},
        gran_pairs,
        n_exact_smirks=n_exact_smirks,
    )
    tbox, abox = nodes_to_graphs(nodes)

    report.class_count = len(nodes)
    report.individual_count = 0
    report.axiom_counts = {
        "subclassof": sum(1 for _ in tbox.triples((None, RDFS.subClassOf, None))),
        "labels": sum(1 for _ in tbox.triples((None, RDFS.label, None))),
    }
    n_smirks = sum(1 for _ in abox.triples((None, SMIRKS, None)))
    n_fg = len({s for s, _, _ in abox.triples((None, HAS_FG, None))})
    n_mech = len({s for s, _, _ in abox.triples((None, HAS_MECH, None))})
    extra = {
        "dropped_other": stats["dropped_other"],
        "dropped_conflict": stats["dropped_conflict"],
        "source_nodes": stats["source_nodes"],
        "smirks_literals": n_smirks,
        "classes_with_fg": n_fg,
        "classes_with_mechanism": n_mech,
        "template_classes": len(templates),
        "granularity_smirks": len(gran_pairs),
        "skip_consistency_reason": None,
    }

    out = Path(out_dir)
    if check_consistency:
        extra["skip_consistency_reason"] = None
    else:
        extra["skip_consistency_reason"] = (
            "HermiT not run on the full prefix tree (owlready2/HermiT is slow "
            "at ~14k classes). Asserted hierarchy is acyclic and prefix-closed."
        )
        report.messages.append(extra["skip_consistency_reason"])
        report.consistent = None

    _write_cartridge_files(
        out,
        cartridge_id=cartridge_id,
        tbox=tbox,
        abox=abox,
        report=report,
        source_names=[p.name for p in [tax_path, tpl_path, *gran_paths]],
        extra=extra,
    )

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
        extra["skip_consistency_reason"] = None
        payload = report.as_dict()
        payload.update(extra)
        (out / "build_report.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    report.duration_s = time.perf_counter() - t0
    payload = report.as_dict()
    payload.update(extra)
    payload["duration_s"] = report.duration_s
    (out / "build_report.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return report


def default_rxclass_data_dir() -> Path:
    from kcp.eval.paths import REPO_ROOT

    return REPO_ROOT / "data" / "ReactionClassifier" / "src" / "reactionclassifier" / "data"


def default_granularity_paths(taxonomy_path: str | Path) -> list[Path]:
    parent = Path(taxonomy_path).parent
    out: list[Path] = []
    for name in ("granularity_examples.json", "granularity_examples_medchem.json"):
        path = parent / name
        if path.is_file():
            out.append(path)
    return out
