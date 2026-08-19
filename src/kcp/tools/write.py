"""
Sub-phase 8: The Write Path

Implements `assert`, `validate`, `retract`, and `provenance_query` tools.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

import rdflib
from pyoxigraph import Literal, NamedNode
from rdflib.namespace import RDF, RDFS, XSD

from kcp.errors import err, ok
from kcp.manifest import Cartridge
from kcp.reasoner import check_consistency_with_triples, resolve_iri
from kcp.store import (
    GRAPH_PROV,
    GRAPH_VALIDATED,
    KcpStore,
    authored_graph_iri,
)

Clock = Callable[[], str]

PROV = "http://www.w3.org/ns/prov#"
KCP = "https://kcp.dev/schema#"
RDF_TYPE = str(RDF.type)
RDF_SUBJECT = str(RDF.subject)
RDF_PREDICATE = str(RDF.predicate)
RDF_OBJECT = str(RDF.object)
PROV_ENTITY = f"{PROV}Entity"
PROV_GENERATED_AT = f"{PROV}generatedAtTime"
PROV_WAS_ATTRIBUTED_TO = f"{PROV}wasAttributedTo"
KCP_CONFIDENCE = f"{KCP}confidence"
KCP_VALIDATION_STATUS = f"{KCP}validationStatus"
KCP_RATIONALE = f"{KCP}rationale"
KCP_DERIVED_FROM = f"{KCP}derivedFrom"
KCP_SESSION = f"{KCP}sessionId"
DEFAULT_AGENT = f"{KCP}agent_kcp"
STMT_BASE = "https://kcp.dev/stmt/"

ObjectTerm = str | tuple[str, str | None, str | None]  # uri | (value, datatype, lang)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _expand(token: str, namespaces: dict[str, str]) -> str:
    return resolve_iri(token, namespaces)


def _parse_object(raw: Any, namespaces: dict[str, str]) -> ObjectTerm:
    if isinstance(raw, str):
        if raw.startswith("http://") or raw.startswith("https://") or (
            ":" in raw and raw.split(":", 1)[0] in namespaces
        ):
            try:
                return _expand(raw, namespaces)
            except ValueError:
                return (raw, None, None)
        return (raw, None, None)
    if isinstance(raw, dict):
        value = raw.get("value")
        if not isinstance(value, str):
            raise ValueError("object.value must be a string")
        if raw.get("type") == "uri" or raw.get("uri") is True:
            return _expand(value, namespaces)
        datatype = raw.get("datatype")
        lang = raw.get("lang") or raw.get("xml:lang")
        dt = _expand(datatype, namespaces) if isinstance(datatype, str) else None
        return (value, dt, lang if isinstance(lang, str) else None)
    raise ValueError("object must be a string or {value, datatype?, lang?}")


def _normalize_triple(
    raw: Any, namespaces: dict[str, str]
) -> tuple[str, str, ObjectTerm]:
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        s, p, o = raw
        return (
            _expand(str(s), namespaces),
            _expand(str(p), namespaces),
            _parse_object(o, namespaces),
        )
    if isinstance(raw, dict):
        s = raw.get("s") or raw.get("subject")
        p = raw.get("p") or raw.get("predicate")
        o = raw.get("o") if "o" in raw else raw.get("object")
        if not isinstance(s, str) or not isinstance(p, str):
            raise ValueError("triple requires string subject and predicate")
        return _expand(s, namespaces), _expand(p, namespaces), _parse_object(o, namespaces)
    raise ValueError("triple must be [s,p,o] or {s,p,o}")


def _expand_predicate_list(items: Sequence[str], namespaces: dict[str, str]) -> set[str]:
    out: set[str] = set()
    for item in items:
        token = item.strip().split()[0]
        try:
            out.add(_expand(token, namespaces))
        except ValueError:
            continue
    return out


def _object_to_json(obj: ObjectTerm) -> dict[str, Any]:
    if isinstance(obj, tuple):
        value, datatype, lang = obj
        out: dict[str, Any] = {"type": "literal", "value": value}
        if datatype:
            out["datatype"] = datatype
        if lang:
            out["xml:lang"] = lang
        return out
    return {"type": "uri", "value": obj}


def _new_statement_id() -> str:
    return f"{STMT_BASE}{uuid.uuid4().hex}"


def _augment_namespaces(cartridge: Cartridge) -> dict[str, str]:
    namespaces = dict(cartridge.manifest.namespaces)
    namespaces.setdefault("rdf", str(RDF))
    namespaces.setdefault("rdfs", str(RDFS))
    namespaces.setdefault("owl", "http://www.w3.org/2002/07/owl#")
    namespaces.setdefault("kcp", KCP)
    namespaces.setdefault("xsd", str(XSD))
    namespaces.setdefault("prov", PROV)
    return namespaces


def _write_prov_record(
    store: KcpStore,
    stmt_id: str,
    subject: str,
    predicate: str,
    obj: ObjectTerm,
    *,
    status: str,
    confidence: float,
    rationale: str,
    agent: str,
    timestamp: str,
    session_id: str,
    derived_from: Sequence[str] | None,
) -> None:
    store.add_triple(stmt_id, RDF_TYPE, PROV_ENTITY, GRAPH_PROV)
    store.add_triple(stmt_id, RDF_SUBJECT, subject, GRAPH_PROV)
    store.add_triple(stmt_id, RDF_PREDICATE, predicate, GRAPH_PROV)
    store.add_triple(stmt_id, RDF_OBJECT, obj, GRAPH_PROV)
    store.add_triple(
        stmt_id,
        PROV_GENERATED_AT,
        (timestamp, str(XSD.dateTime), None),
        GRAPH_PROV,
    )
    store.add_triple(stmt_id, PROV_WAS_ATTRIBUTED_TO, agent, GRAPH_PROV)
    store.add_triple(
        stmt_id,
        KCP_CONFIDENCE,
        (str(confidence), str(XSD.decimal), None),
        GRAPH_PROV,
    )
    store.add_triple(stmt_id, KCP_VALIDATION_STATUS, (status, None, None), GRAPH_PROV)
    store.add_triple(stmt_id, KCP_RATIONALE, (rationale, None, None), GRAPH_PROV)
    store.add_triple(stmt_id, KCP_SESSION, (session_id, None, None), GRAPH_PROV)
    if derived_from:
        for src in derived_from:
            store.add_triple(stmt_id, KCP_DERIVED_FROM, src, GRAPH_PROV)


def _set_validation_status(store: KcpStore, stmt_id: str, status: str) -> None:
    subj = NamedNode(stmt_id)
    pred = NamedNode(KCP_VALIDATION_STATUS)
    graph = NamedNode(GRAPH_PROV)
    for quad in list(store.raw.quads_for_pattern(subj, pred, None, graph)):
        store.raw.remove(quad)
    store.add_triple(stmt_id, KCP_VALIDATION_STATUS, (status, None, None), GRAPH_PROV)


def _read_prov_literal(store: KcpStore, stmt_id: str, predicate: str) -> str | None:
    for quad in store.raw.quads_for_pattern(
        NamedNode(stmt_id), NamedNode(predicate), None, NamedNode(GRAPH_PROV)
    ):
        return str(getattr(quad.object, "value", quad.object))
    return None


def _read_prov_uri(store: KcpStore, stmt_id: str, predicate: str) -> str | None:
    for quad in store.raw.quads_for_pattern(
        NamedNode(stmt_id), NamedNode(predicate), None, NamedNode(GRAPH_PROV)
    ):
        return getattr(quad.object, "value", str(quad.object))
    return None


def _load_statement_triple(
    store: KcpStore, stmt_id: str
) -> tuple[str, str, ObjectTerm] | None:
    subj = _read_prov_uri(store, stmt_id, RDF_SUBJECT)
    pred = _read_prov_uri(store, stmt_id, RDF_PREDICATE)
    if not subj or not pred:
        return None
    for quad in store.raw.quads_for_pattern(
        NamedNode(stmt_id), NamedNode(RDF_OBJECT), None, NamedNode(GRAPH_PROV)
    ):
        obj = quad.object
        if isinstance(obj, NamedNode):
            return subj, pred, obj.value
        if isinstance(obj, Literal):
            dt = obj.datatype.value if obj.datatype is not None else None
            return subj, pred, (obj.value, dt, obj.language)
    return None


def _statement_exists(store: KcpStore, stmt_id: str) -> bool:
    quads = list(
        store.raw.quads_for_pattern(
            NamedNode(stmt_id), NamedNode(RDF_TYPE), None, NamedNode(GRAPH_PROV)
        )
    )
    return len(quads) > 0


def _pending_statement_ids(store: KcpStore) -> list[str]:
    ids: list[str] = []
    for quad in store.raw.quads_for_pattern(
        None, NamedNode(KCP_VALIDATION_STATUS), None, NamedNode(GRAPH_PROV)
    ):
        obj = quad.object
        if isinstance(obj, Literal) and obj.value == "pending":
            ids.append(quad.subject.value)
    return sorted(ids)


def assert_knowledge(
    store: KcpStore,
    cartridge: Cartridge,
    triples: Sequence[Any],
    rationale: str,
    confidence: float,
    *,
    derived_from: Sequence[str] | None = None,
    session_id: str = "test",
    clock: Clock | None = None,
    agent: str = DEFAULT_AGENT,
) -> dict[str, Any]:
    """Stage triples into :authored/{session} with PROV status=pending."""
    contract = cartridge.manifest.knowledge_building_contract
    if not contract.writable:
        return err(
            "not_writable",
            "cartridge knowledge_building_contract.writable is false",
        )
    if not isinstance(triples, (list, tuple)) or not triples:
        return err("bad_request", "triples must be a non-empty list")
    if not isinstance(rationale, str) or not rationale.strip():
        return err("bad_request", "rationale must be a non-empty string")
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        return err("bad_request", "confidence must be a number")
    if not 0.0 <= conf <= 1.0:
        return err("bad_request", "confidence must be between 0 and 1")

    namespaces = _augment_namespaces(cartridge)
    forbidden = _expand_predicate_list(contract.forbidden, namespaces)
    allowed = _expand_predicate_list(contract.allowed_predicates, namespaces)

    normalized: list[tuple[str, str, ObjectTerm]] = []
    try:
        for raw in triples:
            s, p, o = _normalize_triple(raw, namespaces)
            if p in forbidden:
                return err(
                    "forbidden_predicate",
                    f"predicate {p!r} is forbidden by knowledge_building_contract",
                )
            if allowed and p not in allowed:
                return err(
                    "predicate_not_allowed",
                    f"predicate {p!r} is not in allowed_predicates",
                )
            normalized.append((s, p, o))
    except ValueError as exc:
        return err("bad_request", str(exc))

    derived_iris: list[str] | None = None
    if derived_from is not None:
        try:
            derived_iris = [_expand(str(x), namespaces) for x in derived_from]
        except ValueError as exc:
            return err("bad_request", str(exc))

    ts = (clock or _utc_now)()
    authored = authored_graph_iri(session_id)
    statement_ids: list[str] = []
    for s, p, o in normalized:
        stmt_id = _new_statement_id()
        store.add_triple(s, p, o, authored)
        _write_prov_record(
            store,
            stmt_id,
            s,
            p,
            o,
            status="pending",
            confidence=conf,
            rationale=rationale,
            agent=agent,
            timestamp=ts,
            session_id=session_id,
            derived_from=derived_iris,
        )
        statement_ids.append(stmt_id)

    return ok({"statement_ids": statement_ids, "status": "pending"})


def provenance_query(
    store: KcpStore,
    iri_or_statement_id: str,
) -> dict[str, Any]:
    """Return PROV-O record(s) for a statement id or subject IRI."""
    if not isinstance(iri_or_statement_id, str) or not iri_or_statement_id.strip():
        return err("bad_request", "iri or statement_id must be a non-empty string")

    target = iri_or_statement_id.strip()
    stmt_ids: list[str] = []
    if _statement_exists(store, target):
        stmt_ids = [target]
    else:
        for quad in store.raw.quads_for_pattern(
            None, NamedNode(RDF_SUBJECT), NamedNode(target), NamedNode(GRAPH_PROV)
        ):
            stmt_ids.append(quad.subject.value)
        stmt_ids = sorted(set(stmt_ids))

    if not stmt_ids:
        return err("not_found", f"no provenance for {target!r}")

    records: list[dict[str, Any]] = []
    for stmt_id in stmt_ids:
        triple = _load_statement_triple(store, stmt_id)
        if triple is None:
            continue
        s, p, o = triple
        derived: list[str] = []
        for quad in store.raw.quads_for_pattern(
            NamedNode(stmt_id),
            NamedNode(KCP_DERIVED_FROM),
            None,
            NamedNode(GRAPH_PROV),
        ):
            derived.append(getattr(quad.object, "value", str(quad.object)))
        records.append(
            {
                "statement_id": stmt_id,
                "subject": s,
                "predicate": p,
                "object": _object_to_json(o),
                "validationStatus": _read_prov_literal(
                    store, stmt_id, KCP_VALIDATION_STATUS
                ),
                "confidence": _read_prov_literal(store, stmt_id, KCP_CONFIDENCE),
                "generatedAtTime": _read_prov_literal(
                    store, stmt_id, PROV_GENERATED_AT
                ),
                "wasAttributedTo": _read_prov_uri(
                    store, stmt_id, PROV_WAS_ATTRIBUTED_TO
                ),
                "rationale": _read_prov_literal(store, stmt_id, KCP_RATIONALE),
                "sessionId": _read_prov_literal(store, stmt_id, KCP_SESSION),
                "derivedFrom": derived,
            }
        )

    if len(records) == 1:
        return ok(records[0])
    return ok({"records": records})


def _candidate_triples_for_ids(
    store: KcpStore, statement_ids: Sequence[str]
) -> list[tuple[str, str, ObjectTerm]] | dict[str, Any]:
    triples: list[tuple[str, str, ObjectTerm]] = []
    for stmt_id in statement_ids:
        if not _statement_exists(store, stmt_id):
            return err("not_found", f"unknown statement_id {stmt_id!r}")
        triple = _load_statement_triple(store, stmt_id)
        if triple is None:
            return err("internal", f"incomplete provenance for {stmt_id!r}")
        triples.append(triple)
    return triples


def _run_shacl(
    cartridge: Cartridge,
    candidate: Sequence[tuple[str, str, ObjectTerm]],
) -> tuple[bool, list[str]]:
    from pyshacl import validate as shacl_validate

    data = rdflib.Graph()
    data.parse(cartridge.tbox_path, format="turtle")
    data.parse(cartridge.abox_path, format="turtle")
    for s, p, o in candidate:
        if isinstance(o, tuple):
            value, datatype, lang = o
            if datatype:
                obj: Any = rdflib.Literal(value, datatype=rdflib.URIRef(datatype))
            elif lang:
                obj = rdflib.Literal(value, lang=lang)
            else:
                obj = rdflib.Literal(value)
        else:
            obj = rdflib.URIRef(o)
        data.add((rdflib.URIRef(s), rdflib.URIRef(p), obj))

    shapes = rdflib.Graph()
    shapes.parse(cartridge.shapes_path, format="turtle")
    conforms, _, results_text = shacl_validate(
        data,
        shacl_graph=shapes,
        inference="rdfs",
        abort_on_first=False,
        meta_shacl=False,
        advanced=True,
        inplace=False,
    )
    reports: list[str] = []
    if not conforms and results_text:
        reports.append(str(results_text))
    return bool(conforms), reports


def validate(
    store: KcpStore,
    cartridge: Cartridge,
    statement_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run validation_pipeline; on pass copy triples into :validated."""
    if statement_ids is None:
        ids = _pending_statement_ids(store)
    else:
        if not isinstance(statement_ids, (list, tuple)):
            return err("bad_request", "statement_ids must be a list")
        ids = list(statement_ids)
    if not ids:
        return err("bad_request", "no pending statements to validate")

    loaded = _candidate_triples_for_ids(store, ids)
    if isinstance(loaded, dict):
        return loaded
    candidates = loaded

    pipeline = list(cartridge.manifest.knowledge_building_contract.validation_pipeline)
    reports: list[str] = []

    if "shacl" in pipeline:
        conforms, shacl_reports = _run_shacl(cartridge, candidates)
        if not conforms:
            for stmt_id in ids:
                _set_validation_status(store, stmt_id, "rejected")
            return ok(
                {
                    "status": "rejected",
                    "stage": "shacl",
                    "statement_ids": ids,
                    "reports": shacl_reports,
                }
            )

    if "owl_consistency" in pipeline:
        uri_triples: list[tuple[str, str, str]] = []
        literal_triples: list[tuple[str, str, ObjectTerm]] = []
        for s, p, o in candidates:
            if isinstance(o, str):
                uri_triples.append((s, p, o))
            else:
                literal_triples.append((s, p, o))
        snap = check_consistency_with_triples(
            cartridge, uri_triples, literal_triples=literal_triples
        )
        if not snap["consistent"]:
            for stmt_id in ids:
                _set_validation_status(store, stmt_id, "rejected")
            return ok(
                {
                    "status": "rejected",
                    "stage": "owl_consistency",
                    "statement_ids": ids,
                    "reports": snap.get(
                        "explanations", ["ontology is inconsistent"]
                    ),
                }
            )

    for stmt_id, (s, p, o) in zip(ids, candidates, strict=True):
        _set_validation_status(store, stmt_id, "passed")
        store.add_triple(s, p, o, GRAPH_VALIDATED)

    return ok({"status": "passed", "statement_ids": ids, "reports": reports})


def retract(
    store: KcpStore,
    statement_ids: Sequence[str],
) -> dict[str, Any]:
    """Remove authored statements, validated copies, and provenance."""
    if not isinstance(statement_ids, (list, tuple)) or not statement_ids:
        return err("bad_request", "statement_ids must be a non-empty list")

    removed: list[str] = []
    for stmt_id in statement_ids:
        if not isinstance(stmt_id, str) or not stmt_id.strip():
            return err("bad_request", "statement_ids must be non-empty strings")
        if not _statement_exists(store, stmt_id):
            return err("not_found", f"unknown statement_id {stmt_id!r}")

        triple = _load_statement_triple(store, stmt_id)
        session = _read_prov_literal(store, stmt_id, KCP_SESSION) or "test"
        if triple is not None:
            s, p, o = triple
            store.remove_triple(s, p, o, authored_graph_iri(session))
            store.remove_triple(s, p, o, GRAPH_VALIDATED)

        for quad in list(
            store.raw.quads_for_pattern(
                NamedNode(stmt_id), None, None, NamedNode(GRAPH_PROV)
            )
        ):
            store.raw.remove(quad)
        removed.append(stmt_id)

    return ok({"retracted": removed})
