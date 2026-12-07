"""Task-suite validation: schema, closed-book fairness and multi-hop witness paths."""

from __future__ import annotations

import re
from collections import deque
from typing import Any

from kcp.eval.scoring import DegenerateExpectationError, canonicalize_smiles, validate_task
from kcp.store import KcpStore

DIFFICULTY_TAGS = frozenset({"lookup", "one-hop", "multi-hop", "reason", "structure"})

RDFS_SUBCLASS_OF = "http://www.w3.org/2000/01/rdf-schema#subClassOf"
RO_CONJUGATE_BASE_OF = "http://purl.obolibrary.org/obo/RO_0018033"
RO_CONJUGATE_ACID_OF = "http://purl.obolibrary.org/obo/RO_0018034"

_WITNESS_OP_TO_PREDICATE = {
    "rdfs:subClassOf": RDFS_SUBCLASS_OF,
    "subclass": RDFS_SUBCLASS_OF,
    "subClassOf": RDFS_SUBCLASS_OF,
    # If X is conjugate-acid-of Y, Y is the conjugate base requested from X.
    "conjugate_base": RO_CONJUGATE_ACID_OF,
    # If X is conjugate-base-of Y, Y is the conjugate acid requested from X.
    "conjugate_acid": RO_CONJUGATE_BASE_OF,
    RO_CONJUGATE_BASE_OF: RO_CONJUGATE_BASE_OF,
    RO_CONJUGATE_ACID_OF: RO_CONJUGATE_ACID_OF,
    RDFS_SUBCLASS_OF: RDFS_SUBCLASS_OF,
}

_FAIR_FORBIDDEN_RE = re.compile(
    r"(?ix)"
    r"(?:\b\d+(?:\.\d+){2,}\b)"  # dotted codes 1.3.5.80
    r"|(?:https?://)"
    r"|(?:\bkcp\.dev\b)"
    r"|(?:\bC_\d+_\d+)"
    r"|(?:\btaxonomy\b)"
    r"|(?:\bontology\b)"
    r"|(?:\bcartridge\b)"
    r"|(?:reactionclassifier)"
    r"|(?:label\s+of)"
    r"|(?:cond:)"
)
_DOTTED_CODE_RE = re.compile(r"^\d+(?:\.\d+){1,}$")


class TaskValidationError(ValueError):
    pass


def _subject_exists(store: KcpStore, iri: str) -> bool:
    try:
        result = store.query(f"ASK {{ <{iri}> ?p ?o }}")
        return bool(result.boolean)
    except Exception:  # noqa: BLE001
        return False


def _two_edge_witness(store: KcpStore, start: str, end: str) -> bool:
    q = f"""
    ASK {{
      <{start}> ?p1 ?mid .
      ?mid ?p2 <{end}> .
      FILTER(isIRI(?mid))
    }}
    """
    try:
        return bool(store.query(q).boolean)
    except Exception:  # noqa: BLE001
        return False


def _witness_iris(task: dict[str, Any]) -> list[str]:
    raw = task.get("witness_iris") or task.get("witness_path") or []
    return [str(iri) for iri in raw if str(iri).strip()]


def _witness_predicates(task: dict[str, Any], hop_count: int) -> list[str]:
    raw = task.get("witness_ops") or []
    predicates = [_WITNESS_OP_TO_PREDICATE.get(str(op), str(op)) for op in raw if str(op).strip()]
    if not predicates:
        family = str(task.get("family") or "")
        default = RDFS_SUBCLASS_OF if family.startswith(("rx", "f", "mh-rx")) else ""
        if default:
            predicates = [default] * hop_count
    return predicates


def _edge_exists(store: KcpStore, start: str, predicate: str, end: str) -> bool:
    try:
        query = f"ASK {{ <{start}> <{predicate}> <{end}> }}"
        return bool(store.query(query).boolean)
    except Exception:  # noqa: BLE001
        return False


def _adjacent_iris(store: KcpStore, iri: str, predicates: set[str]) -> set[str]:
    values = " ".join(f"<{predicate}>" for predicate in sorted(predicates))
    query = f"""
    SELECT DISTINCT ?next WHERE {{
      <{iri}> ?p ?next .
      VALUES ?p {{ {values} }}
      FILTER(isIRI(?next))
    }}
    """
    try:
        return {
            str((row.get("next") or {}).get("value"))
            for row in store.query(query).bindings
            if (row.get("next") or {}).get("value")
        }
    except Exception:  # noqa: BLE001
        return set()


def _shortest_path_length(
    store: KcpStore,
    start: str,
    end: str,
    predicates: set[str],
    *,
    max_hops: int,
) -> int | None:
    """Shortest directed path over the task's asserted relation vocabulary."""
    if start == end:
        return 0
    queue: deque[tuple[str, int]] = deque([(start, 0)])
    seen = {start}
    while queue:
        current, depth = queue.popleft()
        if depth >= max_hops:
            continue
        for nxt in _adjacent_iris(store, current, predicates):
            if nxt == end:
                return depth + 1
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, depth + 1))
    return None


def validate_multihop_witness(task: dict[str, Any], store: KcpStore) -> list[str]:
    """Validate an ordered exact-hop witness and reject shorter graph paths."""
    tid = str(task.get("id") or "<unknown>")
    errors: list[str] = []
    try:
        hop_count = int(task.get("hop_count"))
    except (TypeError, ValueError):
        return [f"task {tid}: multi-hop task needs integer hop_count"]
    if hop_count not in {2, 3}:
        errors.append(f"task {tid}: hop_count must be 2 or 3, got {hop_count}")

    iris = _witness_iris(task)
    if len(iris) != hop_count + 1:
        errors.append(f"task {tid}: witness needs {hop_count + 1} ordered IRIs, got {len(iris)}")
        return errors

    predicates = _witness_predicates(task, hop_count)
    if len(predicates) != hop_count:
        errors.append(f"task {tid}: witness needs {hop_count} operations, got {len(predicates)}")
        return errors
    unsupported = [p for p in predicates if p not in set(_WITNESS_OP_TO_PREDICATE.values())]
    if unsupported:
        errors.append(f"task {tid}: unsupported witness predicates {unsupported}")
        return errors

    for iri in iris:
        if not _subject_exists(store, iri):
            errors.append(f"task {tid}: witness IRI not in cartridge: {iri}")
    for index, predicate in enumerate(predicates):
        if not _edge_exists(store, iris[index], predicate, iris[index + 1]):
            errors.append(f"task {tid}: missing witness edge {iris[index]} -[{predicate}]-> {iris[index + 1]}")

    predicate_set = set(predicates)
    shortest = _shortest_path_length(
        store,
        iris[0],
        iris[-1],
        predicate_set,
        max_hops=hop_count,
    )
    if shortest is None:
        errors.append(f"task {tid}: witness endpoint is unreachable within {hop_count} hops")
    elif shortest != hop_count:
        errors.append(f"task {tid}: witness is not exact-hop; shortest path is {shortest}, declared {hop_count}")

    # Unambiguous endpoint: every non-terminal node must have exactly one
    # successor via its witness relation, so "the conjugate base of the
    # conjugate base of X" (or "the ancestor N steps up") has one answer.
    for index, predicate in enumerate(predicates):
        successors = _adjacent_iris(store, iris[index], {predicate})
        if len(successors) != 1:
            errors.append(
                f"task {tid}: ambiguous witness at hop {index + 1}: "
                f"{iris[index]} has {len(successors)} successors via {predicate}"
            )
    return errors


def _entity_terms(store: KcpStore, iri: str) -> list[str]:
    """Preferred label + exact synonyms for an entity, for leak detection."""
    query = f"""
    SELECT ?t WHERE {{
      <{iri}> ?p ?t .
      VALUES ?p {{
        <http://www.w3.org/2000/01/rdf-schema#label>
        <http://www.geneontology.org/formats/oboInOwl#hasExactSynonym>
      }}
      FILTER(isLiteral(?t))
    }}
    """
    try:
        return [
            str((row.get("t") or {}).get("value"))
            for row in store.query(query).bindings
            if (row.get("t") or {}).get("value")
        ]
    except Exception:  # noqa: BLE001
        return []


def _term_in_text(term: str, text: str) -> bool:
    term = (term or "").strip()
    if len(term) < 3:
        return False
    return re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE) is not None


def multihop_question_fairness_errors(task: dict[str, Any], store: KcpStore) -> list[str]:
    """Question must not expose intermediate witness nodes or the gold answer."""
    tid = str(task.get("id") or "<unknown>")
    question = str(task.get("question") or "")
    iris = _witness_iris(task)
    if len(iris) < 2:
        return []
    errors: list[str] = []
    for iri in iris[1:-1]:  # intermediates only
        for term in _entity_terms(store, iri):
            if _term_in_text(term, question):
                errors.append(f"task {tid}: question exposes intermediate witness node {iri} via {term!r}")
                break
    # Boolean/forced-choice tasks legitimately name the endpoint (or foils) in
    # the prompt, so they set endpoint_in_prompt; open-ended tasks must not leak
    # the answer entity.
    if not task.get("endpoint_in_prompt"):
        for term in _entity_terms(store, iris[-1]):  # gold answer entity
            if _term_in_text(term, question):
                errors.append(f"task {tid}: question leaks the gold answer via {term!r}")
                break
    return errors


def question_is_fair(question: str) -> bool:
    """True when question text does not leak ontology/cartridge machinery."""
    return _FAIR_FORBIDDEN_RE.search(question or "") is None


def _gold_needles(task: dict[str, Any]) -> list[str]:
    expect = task.get("expect") or {}
    out: list[str] = []
    for key in ("answer_contains", "answer_any"):
        for item in expect.get(key) or []:
            out.append(str(item))
    return out


def fairness_errors(task: dict[str, Any]) -> list[str]:
    """Load-time fairness violations (ontology-invisible chemistry QA)."""
    tid = str(task.get("id") or "<unknown>")
    errors: list[str] = []
    question = str(task.get("question") or "")
    if not question.strip():
        errors.append(f"task {tid}: empty question")
    elif not question_is_fair(question):
        errors.append(f"task {tid}: question fails fair-questions filter")
    tags = list(task.get("tags") or [])
    if "structure" in tags and ">>" not in question:
        errors.append(f"task {tid}: SMIRKS/structure item missing pattern stimulus")
    for needle in _gold_needles(task):
        if _DOTTED_CODE_RE.match(needle.strip()) or needle.startswith("http"):
            errors.append(f"task {tid}: gold looks like a class code/IRI: {needle!r}")
        if not question_is_fair(needle):
            errors.append(f"task {tid}: gold leaks ontology terms: {needle!r}")
    return errors


def validate_task_suite(
    tasks: list[dict[str, Any]],
    *,
    store: KcpStore | None = None,
    fair_questions: bool = False,
) -> list[str]:
    """Return a list of human-readable errors (empty if ok)."""
    errors: list[str] = []
    seen: set[str] = set()
    for task in tasks:
        tid = str(task.get("id") or "")
        if not tid:
            errors.append("task missing id")
            continue
        if tid in seen:
            errors.append(f"duplicate id {tid}")
        seen.add(tid)
        try:
            validate_task(task)
        except DegenerateExpectationError as exc:
            errors.append(str(exc))
        tags = list(task.get("tags") or [])
        diff = [t for t in tags if t in DIFFICULTY_TAGS]
        if len(diff) != 1:
            errors.append(f"task {tid}: need exactly one difficulty tag {sorted(DIFFICULTY_TAGS)}, got {diff}")
        expect = task.get("expect") or {}
        for smi in expect.get("smiles_equals") or []:
            if canonicalize_smiles(str(smi)) is None:
                errors.append(f"task {tid}: smiles_equals value does not parse: {smi!r}")
        if fair_questions:
            errors.extend(fairness_errors(task))
        if store is not None:
            for iri in expect.get("grounding_iris") or []:
                if not _subject_exists(store, str(iri)):
                    errors.append(f"task {tid}: grounding IRI not in cartridge: {iri}")
            if "multi-hop" in tags:
                witness = _witness_iris(task)
                if witness or task.get("hop_count") is not None:
                    errors.extend(validate_multihop_witness(task, store))
                    if fair_questions:
                        errors.extend(multihop_question_fairness_errors(task, store))
                else:
                    iris = [str(i) for i in (expect.get("grounding_iris") or [])]
                    if len(iris) >= 2 and not _two_edge_witness(store, iris[0], iris[1]):
                        errors.append(
                            f"task {tid}: multi-hop lacks a two-edge witness path "
                            f"between grounding IRIs {iris[0]} → {iris[1]}"
                        )
                if not witness and task.get("hop_count") is not None:
                    errors.append(f"task {tid}: exact-hop task must store ordered witness_iris")
    return errors
