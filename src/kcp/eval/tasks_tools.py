"""Task suite drafting and validation (A-B2)."""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path
from typing import Any

from kcp.eval.paths import cartridge_path, tasks_dir
from kcp.eval.scoring import DegenerateExpectationError, canonicalize_smiles, validate_task
from kcp.manifest import load_cartridge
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

_SCHEMA_IRI_MARKERS = (
    "schema#",
    "chebiId",
    "boilingPoint",
    "mini-test#",
    "textbook-chem#smiles",
    "textbook-chem#hasFragment",
)

# Load-time fairness: questions must be chemistry a closed-book expert could attempt.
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
_SNAR_RE = re.compile(r"(?i)nucleophilic\s+aromatic|\bSNAr\b")
_MAX_SMIRKS_QUESTION_CHARS = 400
_FAMILY_PARAPHRASE = {
    "N-arylation with Ar-X": "N-arylation with aryl halides",
}

_LABEL_SPARQL = """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?iri ?label WHERE {
  ?iri rdfs:label ?label .
}
LIMIT 200
"""

_ONE_HOP_SPARQL = """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?s ?sl ?p ?o ?ol WHERE {
  ?s ?p ?o .
  ?s rdfs:label ?sl .
  OPTIONAL { ?o rdfs:label ?ol }
  FILTER(isIRI(?o))
  FILTER(?p != rdfs:label)
}
LIMIT 200
"""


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
    predicates = [
        _WITNESS_OP_TO_PREDICATE.get(str(op), str(op))
        for op in raw
        if str(op).strip()
    ]
    if not predicates:
        family = str(task.get("family") or "")
        default = (
            RDFS_SUBCLASS_OF
            if family.startswith(("rx", "f", "mh-rx"))
            else ""
        )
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
        errors.append(
            f"task {tid}: witness needs {hop_count + 1} ordered IRIs, got {len(iris)}"
        )
        return errors

    predicates = _witness_predicates(task, hop_count)
    if len(predicates) != hop_count:
        errors.append(
            f"task {tid}: witness needs {hop_count} operations, got {len(predicates)}"
        )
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
            errors.append(
                f"task {tid}: missing witness edge {iris[index]} "
                f"-[{predicate}]-> {iris[index + 1]}"
            )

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
        errors.append(
            f"task {tid}: witness is not exact-hop; shortest path is {shortest}, "
            f"declared {hop_count}"
        )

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


def multihop_question_fairness_errors(
    task: dict[str, Any], store: KcpStore
) -> list[str]:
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
                errors.append(
                    f"task {tid}: question exposes intermediate witness node "
                    f"{iri} via {term!r}"
                )
                break
    # Boolean/forced-choice tasks legitimately name the endpoint (or foils) in
    # the prompt, so they set endpoint_in_prompt; open-ended tasks must not leak
    # the answer entity.
    if not task.get("endpoint_in_prompt"):
        for term in _entity_terms(store, iris[-1]):  # gold answer entity
            if _term_in_text(term, question):
                errors.append(
                    f"task {tid}: question leaks the gold answer via {term!r}"
                )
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
            errors.append(
                f"task {tid}: need exactly one difficulty tag "
                f"{sorted(DIFFICULTY_TAGS)}, got {diff}"
            )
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
                        errors.extend(
                            multihop_question_fairness_errors(task, store)
                        )
                else:
                    iris = [str(i) for i in (expect.get("grounding_iris") or [])]
                    if len(iris) >= 2 and not _two_edge_witness(store, iris[0], iris[1]):
                        errors.append(
                            f"task {tid}: multi-hop lacks a two-edge witness path "
                            f"between grounding IRIs {iris[0]} → {iris[1]}"
                        )
                if not witness and task.get("hop_count") is not None:
                    errors.append(
                        f"task {tid}: exact-hop task must store ordered witness_iris"
                    )
    return errors


def _is_schema_iri(iri: str) -> bool:
    low = str(iri).lower()
    return any(m.lower() in low for m in _SCHEMA_IRI_MARKERS)


def draft_proto_tasks(
    cartridge_id: str,
    *,
    n: int = 12,
    domain: str | None = None,
) -> list[dict[str, Any]]:
    """Sample diverse non-schema tasks for prototype eval (hand-promote after review)."""
    raw = draft_tasks(cartridge_id, n=max(n * 4, 40), domain=domain)
    out: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    for row in raw:
        if len(out) >= n:
            break
        iris = [str(i) for i in (row.get("expect") or {}).get("grounding_iris") or []]
        if any(_is_schema_iri(i) for i in iris):
            continue
        q = str(row.get("question") or "")
        if any(m.lower() in q.lower() for m in _SCHEMA_IRI_MARKERS):
            continue
        tags = list(row.get("tags") or [])
        diff = next((t for t in tags if t in DIFFICULTY_TAGS), None)
        if diff and diff in seen_tags and len(out) >= n // 2:
            continue
        if diff:
            seen_tags.add(diff)
        row = dict(row)
        row.pop("draft", None)
        row.pop("generator_sparql", None)
        out.append(row)
    return out[:n]


def draft_tasks(
    cartridge_id: str,
    *,
    n: int = 20,
    domain: str | None = None,
) -> list[dict[str, Any]]:
    """Propose candidate tasks by walking labels / one-hop edges."""
    cart = load_cartridge(cartridge_path(cartridge_id))
    store = KcpStore.from_cartridge(cart)
    candidates: list[dict[str, Any]] = []

    labels = store.query(_LABEL_SPARQL).bindings
    for i, row in enumerate(labels):
        if len(candidates) >= n:
            break
        iri = (row.get("iri") or {}).get("value")
        label = (row.get("label") or {}).get("value")
        if not iri or not label:
            continue
        candidates.append(
            {
                "id": f"draft_lookup_{i:03d}",
                "question": f"What is the label of <{iri}>?",
                "expect": {
                    "answer_contains": [label],
                    "grounding_iris": [iri],
                },
                "tags": ["lookup", "grounding"],
                "generator_sparql": _LABEL_SPARQL.strip(),
                "draft": True,
            }
        )

    hops = store.query(_ONE_HOP_SPARQL).bindings
    for i, row in enumerate(hops):
        if len(candidates) >= n:
            break
        s = (row.get("s") or {}).get("value")
        sl = (row.get("sl") or {}).get("value")
        ol = (row.get("ol") or {}).get("value")
        o = (row.get("o") or {}).get("value")
        if not (s and sl and o and ol):
            continue
        candidates.append(
            {
                "id": f"draft_onehop_{i:03d}",
                "question": f"What is related to {sl} in the cartridge?",
                "expect": {
                    "answer_contains": [ol],
                    "grounding_iris": [o],
                },
                "tags": ["one-hop", "grounding"],
                "generator_sparql": _ONE_HOP_SPARQL.strip(),
                "draft": True,
            }
        )

    # Structure drafts from SMILES data properties when present.
    smiles_q = """
    SELECT ?iri ?smiles WHERE {
      ?iri ?p ?smiles .
      FILTER(isLiteral(?smiles))
      FILTER(CONTAINS(LCASE(STR(?p)), "smiles"))
    } LIMIT 50
    """
    for i, row in enumerate(store.query(smiles_q).bindings):
        if len(candidates) >= n:
            break
        iri = (row.get("iri") or {}).get("value")
        smi = (row.get("smiles") or {}).get("value")
        if not iri or not smi or canonicalize_smiles(smi) is None:
            continue
        candidates.append(
            {
                "id": f"draft_struct_{i:03d}",
                "question": f"What is the SMILES for <{iri}>?",
                "expect": {"smiles_equals": [smi], "grounding_iris": [iri]},
                "tags": ["structure", "grounding"],
                "generator_sparql": smiles_q.strip(),
                "draft": True,
            }
        )

    del domain
    return candidates[:n]


def _paraphrase_family(label: str) -> str:
    return _FAMILY_PARAPHRASE.get(label, label)


def _snar_mechanisms(mechs: list[str]) -> bool:
    blob = " ".join(mechs)
    return bool(_SNAR_RE.search(blob))


def _reactant_phrase(label: str) -> str:
    text = label.strip()
    for sep in (" -> ", " → "):
        if sep in text:
            text = text.split(sep, 1)[0].strip()
            break
    lower = text.lower()
    if " + " in text and " to " in lower:
        idx = lower.rfind(" to ")
        if idx > lower.find(" + "):
            text = text[:idx].strip()
    return text


def n_parts_ok(code: str, parts: int) -> bool:
    return len(str(code).split(".")) == parts


def parent_code_walk(code: str) -> set[str]:
    parts = str(code).split(".")
    return {".".join(parts[:n]) for n in range(1, len(parts))}


def _contrast_needle(gold: str, foil: str) -> str | None:
    """Pick a gold substring that does not appear in the foil."""
    gold_l, foil_l = gold.lower(), foil.lower()
    candidates = [gold]
    if "(" in gold and ")" in gold:
        inner = gold[gold.find("(") + 1 : gold.rfind(")")].strip()
        if len(inner) >= 3:
            candidates.append(inner)
    for token in re.split(r"\s+", gold):
        tok = token.strip("()[],")
        if len(tok) >= 4:
            candidates.append(tok)
    for cand in candidates:
        if cand.lower() not in foil_l and cand.lower() in gold_l:
            return cand
    if gold_l != foil_l:
        return gold
    return None


def _task(
    *,
    tid: str,
    question: str,
    expect: dict[str, Any],
    tags: list[str],
    family: str,
    source_iri: str | None = None,
) -> dict[str, Any] | None:
    row: dict[str, Any] = {
        "id": tid,
        "question": question,
        "expect": expect,
        "tags": tags,
        "family": family,
        "draft": True,
    }
    if source_iri:
        row["source_iri"] = source_iri
    if fairness_errors(row):
        return None
    return row


def _load_nodes_for_draft(
    *,
    cartridge_id: str | None,
    taxonomy_path: str | Path | None,
    templates_path: str | Path | None,
    granularity_paths: list[str | Path] | None,
):
    from kcp.builder.rxclass import (
        default_granularity_paths,
        default_rxclass_data_dir,
        iter_granularity_smirks,
        load_json,
        load_rxclass_nodes,
    )

    tax_path = Path(taxonomy_path) if taxonomy_path else None
    tpl_path = Path(templates_path) if templates_path else None
    gran_list = [Path(p) for p in (granularity_paths or [])]
    if tax_path is None:
        data = default_rxclass_data_dir()
        cand = data / "taxonomy.json"
        if cand.is_file():
            tax_path = cand
            tpl_path = tpl_path or (data / "class_to_templates.json")
            if not gran_list:
                gran_list = default_granularity_paths(tax_path)
    if tax_path is None or not tax_path.is_file():
        raise FileNotFoundError(
            "rxclass taxonomy not found; pass --taxonomy or build data/ReactionClassifier"
        )
    taxonomy = {str(k): str(v) for k, v in load_json(tax_path).items()}
    templates: dict[str, list[str]] = {}
    if tpl_path and tpl_path.is_file():
        raw = load_json(tpl_path)
        templates = {str(k): list(v) for k, v in raw.items() if isinstance(v, list)}
    gran_pairs: list[tuple[str, str]] = []
    for gp in gran_list:
        if gp.is_file():
            gran_pairs.extend(iter_granularity_smirks(load_json(gp)))
    nodes, _stats = load_rxclass_nodes(taxonomy, templates, gran_pairs)
    del cartridge_id
    return nodes


def draft_rxclass_tasks(
    *,
    cartridge_id: str | None = "rxclass-core",
    taxonomy_path: str | Path | None = None,
    templates_path: str | Path | None = None,
    granularity_paths: list[str | Path] | None = None,
    n: int = 80,
) -> list[dict[str, Any]]:
    """Draft F1–F4 chemistry QA. Gold is chemistry strings; questions never mention the ontology."""
    nodes = _load_nodes_for_draft(
        cartridge_id=cartridge_id,
        taxonomy_path=taxonomy_path,
        templates_path=templates_path,
        granularity_paths=granularity_paths,
    )
    by_code = {n.code: n for n in nodes}
    quotas = {
        "f1": max(1, n * 20 // 80),
        "f2": max(2, n * 24 // 80),
        "f3": max(1, n * 20 // 80),
        "f4": max(1, n * 16 // 80),
    }
    out: list[dict[str, Any]] = []

    gen_pool: list[tuple[str, str, list[str], str]] = []
    exact_pool: list[tuple[str, str, list[str], str]] = []
    for node in nodes:
        if not node.functional_groups:
            continue
        for smirks in node.generalised_smirks:
            if not smirks or len(smirks) > _MAX_SMIRKS_QUESTION_CHARS or ">>" not in smirks:
                continue
            gen_pool.append((node.code, smirks, node.functional_groups, node.iri))
        if node.generalised_smirks:
            continue
        for smirks in node.smirks:
            if not smirks or len(smirks) > _MAX_SMIRKS_QUESTION_CHARS or ">>" not in smirks:
                continue
            exact_pool.append((node.code, smirks, node.functional_groups, node.iri))
    f1_pool = gen_pool + exact_pool
    seen_smirks: set[str] = set()
    f1_i = 0
    for _code, smirks, fgs, iri in f1_pool:
        if f1_i >= quotas["f1"]:
            break
        if smirks in seen_smirks:
            continue
        seen_smirks.add(smirks)
        row = _task(
            tid=f"rxc_f1_{f1_i:03d}",
            question=(
                f"A reaction matches this SMIRKS: `{smirks}`. "
                "Which reactant functional groups participate?"
            ),
            expect={"answer_contains": list(fgs)},
            tags=["structure", "rxclass-f1"],
            family="f1",
            source_iri=iri,
        )
        if row:
            out.append(row)
            f1_i += 1

    snar_yes = [
        n
        for n in nodes
        if n.functional_groups and _snar_mechanisms(n.mechanisms) and n_parts_ok(n.code, 4)
    ]
    snar_no = [
        n
        for n in nodes
        if n.functional_groups
        and not _snar_mechanisms(n.mechanisms)
        and n_parts_ok(n.code, 4)
    ]
    half = max(1, quotas["f2"] // 2)
    f2_i = 0
    for node in snar_yes[:half]:
        phrase = _reactant_phrase(node.label)
        row = _task(
            tid=f"rxc_f2_{f2_i:03d}",
            question=(
                f"Do {phrase} reactions proceed by nucleophilic aromatic substitution?"
            ),
            expect={"answer_contains": ["yes"]},
            tags=["reason", "rxclass-f2"],
            family="f2-yes",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f2_i += 1
    for node in snar_no[:half]:
        phrase = _reactant_phrase(node.label)
        row = _task(
            tid=f"rxc_f2_{f2_i:03d}",
            question=(
                f"Do {phrase} reactions proceed by nucleophilic aromatic substitution?"
            ),
            expect={"answer_contains": ["no"]},
            tags=["reason", "rxclass-f2"],
            family="f2-no",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f2_i += 1

    f3_yes_pool = []
    for node in nodes:
        if n_parts_ok(node.code, 3) and node.parent and node.parent in by_code:
            parent = by_code[node.parent]
            if parent.label.lower().startswith("cond:"):
                continue
            f3_yes_pool.append((node, parent))
    families = [n for n in nodes if n_parts_ok(n.code, 2)]
    f3_i = 0
    yes_n = max(1, quotas["f3"] // 2)
    for node, parent in f3_yes_pool:
        if f3_i >= yes_n:
            break
        family = _paraphrase_family(parent.label)
        tag = "reason" if f3_i % 2 == 0 else "one-hop"
        row = _task(
            tid=f"rxc_f3_{f3_i:03d}",
            question=f"Is {node.label} a type of {family}?",
            expect={"answer_contains": ["yes"]},
            tags=[tag, "rxclass-f3"],
            family="f3-yes",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f3_i += 1
    for node, parent in f3_yes_pool:
        if f3_i >= quotas["f3"]:
            break
        foil = next(
            (f for f in families if f.code != parent.code and f.code != node.parent),
            None,
        )
        if foil is None:
            continue
        family = _paraphrase_family(foil.label)
        anc = parent_code_walk(node.code)
        if foil.code in anc:
            continue
        tag = "reason" if f3_i % 2 == 0 else "one-hop"
        row = _task(
            tid=f"rxc_f3_{f3_i:03d}",
            question=f"Is {node.label} a type of {family}?",
            expect={"answer_contains": ["no"]},
            tags=[tag, "rxclass-f3"],
            family="f3-no",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f3_i += 1

    tier2_children: dict[str, list[str]] = {}
    for node in nodes:
        if n_parts_ok(node.code, 3) and node.parent:
            tier2_children.setdefault(node.parent, []).append(node.code)
    f4_i = 0
    for node in nodes:
        if f4_i >= quotas["f4"]:
            break
        if not n_parts_ok(node.code, 4) or not node.parent or node.parent not in by_code:
            continue
        tier3 = by_code[node.parent]
        grand = tier3.parent
        siblings = [c for c in (tier2_children.get(grand) or []) if c != tier3.code]
        if not siblings:
            continue
        foil = by_code[siblings[0]]
        gold_label = tier3.label
        foil_label = foil.label
        distinctive = _contrast_needle(gold_label, foil_label)
        if not distinctive:
            continue
        phrase = _reactant_phrase(node.label)
        row = _task(
            tid=f"rxc_f4_{f4_i:03d}",
            question=(
                f"For {phrase}, is the typical classification "
                f"{gold_label} or {foil_label}?"
            ),
            expect={"answer_contains": [distinctive]},
            tags=["one-hop", "rxclass-f4"],
            family="f4",
            source_iri=node.iri,
        )
        if row:
            out.append(row)
            f4_i += 1

    return out[:n]


def write_rxclass_review_sheet(
    candidates: list[dict[str, Any]],
    path: str | Path,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# rxclass candidates review",
        "",
        "**No `tasks.jsonl` yet (by design).** Factor C `rxclass:rxclass-core` stays out of factorial until you promote verified rows here → `evals/tasks/rxclass/tasks.jsonl`.",
        "",
        f"- Candidates: **{len(candidates)}** (`evals/tasks/rxclass/candidates.jsonl`)",
        "- Existing tasks.jsonl: **0**",
        "",
        "Fairness: questions must be closed-book chemistry (SMIRKS, reactant pairs, mechanism names). Do not keep rows that mention codes, IRIs, taxonomy, ontology, cartridge, or `cond:`. Gold is chemistry strings, not class codes.",
        "",
        "Mark each row: **keep** / **edit** / **drop**. Do not promote `draft: true` without fixing gold.",
        "",
        "| id | verdict | family | question (trunc) | gold | tags |",
        "|---|---|---|---|---|---|",
    ]
    for row in candidates:
        q = str(row.get("question") or "").replace("|", "/")
        if len(q) > 90:
            q = q[:87] + "..."
        expect = row.get("expect") or {}
        gold = ", ".join(
            str(x) for x in (expect.get("answer_contains") or expect.get("answer_any") or [])
        )
        gold = gold.replace("|", "/")
        tags = ",".join(row.get("tags") or [])
        family = str(row.get("family") or "")
        lines.append(
            f"| `{row.get('id')}` |  | {family} | {q} | {gold} | {tags} |"
        )
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest


def write_candidates(domain: str, candidates: list[dict[str, Any]]) -> Path:
    out_dir = tasks_dir(domain)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "candidates.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in candidates:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_domain_tasks(domain: str) -> list[dict[str, Any]]:
    path = tasks_dir(domain) / "tasks.jsonl"
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if text and not text.startswith("#"):
            rows.append(json.loads(text))
    return rows
