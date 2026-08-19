"""
Sub-phase 2: Store and the Answer View

Wraps Oxigraph to provide `KcpStore` with named graphs and a defined read set.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

from pyoxigraph import (
    Literal,
    NamedNode,
    Quad,
    QueryBoolean,
    QuerySolutions,
    QueryTriples,
    RdfFormat,
    Store,
)

from kcp.manifest import Cartridge

GRAPH_TBOX = "https://kcp.dev/graph/tbox"
GRAPH_ABOX = "https://kcp.dev/graph/abox"
GRAPH_INFERRED = "https://kcp.dev/graph/inferred"
GRAPH_PROV = "https://kcp.dev/graph/prov"
GRAPH_VALIDATED = "https://kcp.dev/graph/validated"

# Answer view: shipped cartridge + inferred + validated authored only.
# Pending :authored/* is intentionally excluded (P3 quarantine).
READ_SET_IRIS = (GRAPH_TBOX, GRAPH_ABOX, GRAPH_INFERRED, GRAPH_VALIDATED)


def authored_graph_iri(session_id: str = "test") -> str:
    return f"https://kcp.dev/graph/authored/{session_id}"


def _term_to_json(term: Any) -> Any:
    if isinstance(term, NamedNode):
        return {"type": "uri", "value": term.value}
    if isinstance(term, Literal):
        out: dict[str, str] = {"type": "literal", "value": term.value}
        if term.datatype is not None:
            out["datatype"] = term.datatype.value
        if term.language is not None:
            out["xml:lang"] = term.language
        return out
    if term is None:
        return None
    # BlankNode or other
    value = getattr(term, "value", str(term))
    return {"type": "bnode", "value": str(value)}


@dataclass
class QueryResult:
    form: Literal["select", "ask", "construct", "describe"]
    bindings: list[dict[str, Any]] = field(default_factory=list)
    boolean: bool | None = None
    triples: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False


class KcpStore:
    """Oxigraph-backed RDF dataset with KCP graph partitions."""

    def __init__(self, store: Store | None = None) -> None:
        self._store = store or Store()
        self._generation = 0

    @property
    def generation(self) -> int:
        """Monotonic counter bumped on mutating operations (search cache key)."""
        return self._generation

    def _bump(self) -> None:
        self._generation += 1

    @classmethod
    def from_cartridge(cls, cartridge: Cartridge) -> KcpStore:
        store = cls()
        store.load_file(cartridge.tbox_path, GRAPH_TBOX, RdfFormat.TURTLE)
        store.load_file(cartridge.abox_path, GRAPH_ABOX, RdfFormat.TURTLE)
        # Ensure :inferred exists as an empty named graph placeholder by
        # not loading anything; queries still include it in the read set.
        return store

    @property
    def raw(self) -> Store:
        return self._store

    def load_file(self, path: Any, graph_iri: str, fmt: RdfFormat = RdfFormat.TURTLE) -> None:
        self._store.load(path=str(path), format=fmt, to_graph=NamedNode(graph_iri))
        self._bump()

    def add_triple(
        self,
        subject: str,
        predicate: str,
        obj: str | tuple[str, str | None, str | None],
        graph_iri: str,
    ) -> None:
        """Insert one triple into a named graph (test / write-path helper)."""
        s = NamedNode(subject)
        p = NamedNode(predicate)
        if isinstance(obj, tuple):
            value, datatype, lang = obj
            o: Any
            if datatype:
                o = Literal(value, datatype=NamedNode(datatype))
            elif lang:
                o = Literal(value, language=lang)
            else:
                o = Literal(value)
        else:
            o = NamedNode(obj)
        self._store.add(Quad(s, p, o, NamedNode(graph_iri)))
        self._bump()

    def clear_graph(self, graph_iri: str) -> None:
        """Remove all quads from a named graph."""
        g = NamedNode(graph_iri)
        to_remove = list(self._store.quads_for_pattern(None, None, None, g))
        for quad in to_remove:
            self._store.remove(quad)
        self._bump()

    def add_quads(
        self,
        triples: list[tuple[str, str, str]],
        graph_iri: str,
    ) -> None:
        """Insert many URI-URI-URI triples into a named graph."""
        g = NamedNode(graph_iri)
        for subject, predicate, obj in triples:
            self._store.add(
                Quad(NamedNode(subject), NamedNode(predicate), NamedNode(obj), g)
            )
        self._bump()

    def remove_triple(
        self,
        subject: str,
        predicate: str,
        obj: str | tuple[str, str | None, str | None],
        graph_iri: str,
    ) -> bool:
        """Remove one triple from a named graph. Returns True if a quad was removed."""
        s = NamedNode(subject)
        p = NamedNode(predicate)
        g = NamedNode(graph_iri)
        if isinstance(obj, tuple):
            value, datatype, lang = obj
            if datatype:
                o: Any = Literal(value, datatype=NamedNode(datatype))
            elif lang:
                o = Literal(value, language=lang)
            else:
                o = Literal(value)
        else:
            o = NamedNode(obj)
        matches = list(self._store.quads_for_pattern(s, p, o, g))
        if not matches:
            return False
        for quad in matches:
            self._store.remove(quad)
        self._bump()
        return True

    def quads_in_graph(self, graph_iri: str) -> list[Quad]:
        g = NamedNode(graph_iri)
        return list(self._store.quads_for_pattern(None, None, None, g))

    def query_named(self, sparql: str, graph_iri: str) -> QueryResult:
        """Run SPARQL with a single named graph as the default graph."""
        return self._query_with_graphs(sparql, [graph_iri])

    def query(self, sparql: str) -> QueryResult:
        """Run SPARQL against the read set (:tbox ∪ :abox ∪ :inferred ∪ :validated)."""
        return self._query_with_graphs(sparql, list(READ_SET_IRIS))

    def _query_with_graphs(self, sparql: str, graph_iris: list[str]) -> QueryResult:
        default_graph = [NamedNode(iri) for iri in graph_iris]
        result = self._store.query(sparql, default_graph=default_graph)

        if isinstance(result, QueryBoolean):
            return QueryResult(form="ask", boolean=bool(result))

        if isinstance(result, QueryTriples):
            triples: list[dict[str, Any]] = []
            for triple in result:
                triples.append(
                    {
                        "s": _term_to_json(triple.subject),
                        "p": _term_to_json(triple.predicate),
                        "o": _term_to_json(triple.object),
                    }
                )
            return QueryResult(form="construct", triples=triples)

        if isinstance(result, QuerySolutions):
            bindings: list[dict[str, Any]] = []
            vars_ = list(result.variables)
            for solution in result:
                row: dict[str, Any] = {}
                for var in vars_:
                    name = var.value if hasattr(var, "value") else str(var)
                    term = solution[var]
                    if term is not None:
                        row[name] = _term_to_json(term)
                bindings.append(row)
            return QueryResult(form="select", bindings=bindings)

        raise TypeError(f"Unexpected query result type: {type(result)!r}")

    def graph_hash(self, graph_iri: str) -> str:
        """Stable hash of all quads in a named graph (invariant #1)."""
        g = NamedNode(graph_iri)
        lines: list[str] = []
        for quad in self._store.quads_for_pattern(None, None, None, g):
            lines.append(
                f"{quad.subject} {quad.predicate} {quad.object} {quad.graph_name}"
            )
        lines.sort()
        digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        return digest

    def count_quads(self, graph_iri: str | None = None) -> int:
        if graph_iri is None:
            return sum(1 for _ in self._store)
        g = NamedNode(graph_iri)
        return sum(1 for _ in self._store.quads_for_pattern(None, None, None, g))
