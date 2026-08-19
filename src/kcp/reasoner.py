"""
OWL-DL bridge via owlready2 + HermiT.

Loads cartridge TBox/ABox into a temporary world, runs HermiT, and exposes
consistency / subsumption / inferred subclass materialization.
"""

from __future__ import annotations

import tempfile
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import rdflib
from rdflib.namespace import RDFS

from kcp.manifest import Cartridge
from kcp.store import GRAPH_INFERRED, KcpStore

RDFS_SUBCLASS_OF = str(RDFS.subClassOf)


@dataclass
class ReasonerSnapshot:
    """Result of loading + classifying a cartridge ontology."""

    consistent: bool
    explanations: list[str]
    # All entailed subclass pairs (sub_iri, super_iri), excluding owl:Thing / self.
    entailed_subclass: set[tuple[str, str]]
    # Asserted (non-inferred) subclass pairs from the source graphs.
    asserted_subclass: set[tuple[str, str]]


def _merge_to_rdfxml(
    tbox_path: Path,
    abox_path: Path,
    dest: Path,
    *,
    extra_uri_triples: list[tuple[str, str, str]] | None = None,
    extra_literal_triples: list[tuple[str, str, Any]] | None = None,
) -> None:
    g = rdflib.Graph()
    g.parse(tbox_path, format="turtle")
    g.parse(abox_path, format="turtle")
    for s, p, o in extra_uri_triples or ():
        g.add((rdflib.URIRef(s), rdflib.URIRef(p), rdflib.URIRef(o)))
    for s, p, obj in extra_literal_triples or ():
        if isinstance(obj, tuple):
            value, datatype, lang = obj
            if datatype:
                lit: Any = rdflib.Literal(value, datatype=rdflib.URIRef(datatype))
            elif lang:
                lit = rdflib.Literal(value, lang=lang)
            else:
                lit = rdflib.Literal(value)
            g.add((rdflib.URIRef(s), rdflib.URIRef(p), lit))
    g.serialize(dest, format="xml")


def _asserted_subclass_pairs(tbox_path: Path, abox_path: Path) -> set[tuple[str, str]]:
    g = rdflib.Graph()
    g.parse(tbox_path, format="turtle")
    g.parse(abox_path, format="turtle")
    pairs: set[tuple[str, str]] = set()
    for s, _, o in g.triples((None, RDFS.subClassOf, None)):
        if isinstance(s, rdflib.URIRef) and isinstance(o, rdflib.URIRef):
            pairs.add((str(s), str(o)))
    return pairs


@lru_cache(maxsize=16)
def _cached_asserted_subclass_adjacency(
    tbox_path: str,
    abox_path: str,
    tbox_mtime_ns: int,
    abox_mtime_ns: int,
) -> dict[str, tuple[str, ...]]:
    """Load deterministic named-class adjacency from asserted source graphs."""
    del tbox_mtime_ns, abox_mtime_ns  # Values are cache-key invalidators.
    pairs = _asserted_subclass_pairs(Path(tbox_path), Path(abox_path))
    mutable: dict[str, set[str]] = {}
    for sub, sup in pairs:
        mutable.setdefault(sub, set()).add(sup)
    return {sub: tuple(sorted(supers)) for sub, supers in mutable.items()}


def named_class_hierarchy_path(
    cartridge: Cartridge,
    sub: str,
    sup: str,
) -> dict[str, Any]:
    """Return the shortest asserted ``rdfs:subClassOf`` witness, if one exists.

    This is deliberately a graph operation over named classes, not an OWL-DL
    classification. It makes large taxonomies such as rxclass practical while
    leaving the existing HermiT-backed operations unchanged.
    """
    namespaces = cartridge.manifest.namespaces
    sub_iri = resolve_iri(sub, namespaces)
    sup_iri = resolve_iri(sup, namespaces)
    if sub_iri == sup_iri:
        return {"entailed": True, "path": [sub_iri], "hop_count": 0}

    tbox = cartridge.tbox_path
    abox = cartridge.abox_path
    adjacency = _cached_asserted_subclass_adjacency(
        str(tbox.resolve()),
        str(abox.resolve()),
        tbox.stat().st_mtime_ns,
        abox.stat().st_mtime_ns,
    )

    queue: deque[str] = deque([sub_iri])
    predecessor: dict[str, str | None] = {sub_iri: None}
    while queue:
        current = queue.popleft()
        for parent in adjacency.get(current, ()):
            if parent in predecessor:
                continue
            predecessor[parent] = current
            if parent == sup_iri:
                path = [sup_iri]
                while predecessor[path[-1]] is not None:
                    path.append(predecessor[path[-1]])  # type: ignore[arg-type]
                path.reverse()
                return {
                    "entailed": True,
                    "path": path,
                    "hop_count": len(path) - 1,
                }
            queue.append(parent)

    return {"entailed": False, "path": [], "hop_count": None}


def classify_cartridge(
    cartridge: Cartridge,
    *,
    extra_uri_triples: list[tuple[str, str, str]] | None = None,
    extra_literal_triples: list[tuple[str, str, Any]] | None = None,
) -> ReasonerSnapshot:
    """Run HermiT over the cartridge ontology and collect subclass entailments."""
    # Lazy import: keeps non-reason codepaths free of owlready2/Java cost.
    from owlready2 import OwlReadyInconsistentOntologyError, Thing, World
    from owlready2.reasoning import sync_reasoner_hermit

    asserted = _asserted_subclass_pairs(cartridge.tbox_path, cartridge.abox_path)

    with tempfile.TemporaryDirectory(prefix="kcp-reason-") as tmp:
        rdfxml = Path(tmp) / "merged.owl"
        _merge_to_rdfxml(
            cartridge.tbox_path,
            cartridge.abox_path,
            rdfxml,
            extra_uri_triples=extra_uri_triples,
            extra_literal_triples=extra_literal_triples,
        )

        world = World()
        world.get_ontology(rdfxml.resolve().as_uri()).load()

        try:
            sync_reasoner_hermit(world, infer_property_values=False)
            consistent = True
            explanations: list[str] = []
        except OwlReadyInconsistentOntologyError as exc:
            return ReasonerSnapshot(
                consistent=False,
                explanations=[str(exc) or "ontology is inconsistent"],
                entailed_subclass=set(),
                asserted_subclass=asserted,
            )

        entailed: set[tuple[str, str]] = set()
        owl_thing = str(Thing.iri) if hasattr(Thing, "iri") else "http://www.w3.org/2002/07/owl#Thing"
        for cls in world.classes():
            sub_iri = getattr(cls, "iri", None)
            if not sub_iri:
                continue
            for anc in cls.ancestors():
                sup_iri = getattr(anc, "iri", None)
                if not sup_iri or sup_iri == sub_iri or sup_iri == owl_thing:
                    continue
                # Skip RDF/OWL meta classes
                if sup_iri.startswith("http://www.w3.org/2002/07/owl#"):
                    continue
                if sup_iri.startswith("http://www.w3.org/2000/01/rdf-schema#"):
                    continue
                entailed.add((sub_iri, sup_iri))

        return ReasonerSnapshot(
            consistent=consistent,
            explanations=explanations,
            entailed_subclass=entailed,
            asserted_subclass=asserted,
        )


def check_consistency_with_triples(
    cartridge: Cartridge,
    uri_triples: list[tuple[str, str, str]] | None = None,
    *,
    literal_triples: list[tuple[str, str, Any]] | None = None,
) -> dict[str, Any]:
    """Consistency of :tbox ∪ :abox ∪ candidate authored triples."""
    snapshot = classify_cartridge(
        cartridge,
        extra_uri_triples=uri_triples,
        extra_literal_triples=literal_triples,
    )
    out: dict[str, Any] = {"consistent": snapshot.consistent}
    if snapshot.explanations:
        out["explanations"] = snapshot.explanations
    return out


def materialize_inferred(store: KcpStore, snapshot: ReasonerSnapshot) -> int:
    """
    Replace GRAPH_INFERRED with inferred subclass edges not asserted in TBox/ABox.
    Returns the number of triples written.
    """
    inferred = [
        (sub, RDFS_SUBCLASS_OF, sup)
        for sub, sup in sorted(snapshot.entailed_subclass - snapshot.asserted_subclass)
    ]
    store.clear_graph(GRAPH_INFERRED)
    store.add_quads(inferred, GRAPH_INFERRED)
    return len(inferred)


def resolve_iri(token: str, namespaces: dict[str, str]) -> str:
    """Expand `prefix:local` using cartridge namespaces, or return absolute IRIs as-is."""
    if token.startswith("http://") or token.startswith("https://"):
        return token
    if ":" in token:
        prefix, local = token.split(":", 1)
        base = namespaces.get(prefix)
        if base is None:
            raise ValueError(f"unknown prefix {prefix!r}")
        return f"{base}{local}"
    raise ValueError(f"expected absolute IRI or prefixed name, got {token!r}")


def check_consistency(cartridge: Cartridge) -> dict[str, Any]:
    snapshot = classify_cartridge(cartridge)
    out: dict[str, Any] = {"consistent": snapshot.consistent}
    if snapshot.explanations:
        out["explanations"] = snapshot.explanations
    return out


def check_subsumption(
    cartridge: Cartridge,
    sub: str,
    sup: str,
) -> tuple[bool, ReasonerSnapshot]:
    snapshot = classify_cartridge(cartridge)
    if not snapshot.consistent:
        return False, snapshot
    namespaces = cartridge.manifest.namespaces
    sub_iri = resolve_iri(sub, namespaces)
    sup_iri = resolve_iri(sup, namespaces)
    entailed = (sub_iri, sup_iri) in snapshot.entailed_subclass or sub_iri == sup_iri
    # Also treat direct asserted edges as entailed
    if not entailed:
        entailed = (sub_iri, sup_iri) in snapshot.asserted_subclass
    return entailed, snapshot
