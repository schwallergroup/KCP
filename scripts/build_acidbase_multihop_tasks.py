#!/usr/bin/env python3
"""Generate exact two- and three-hop acid-base conjugate task suites.

Enumerates simple, deterministic conjugate chains over RO_0018033 (is conjugate
base of) and RO_0018034 (is conjugate acid of) in
``cartridges/chebi-acidbase/ontology/abox.ttl``. A chain is kept only when it is
an unambiguous *forced* path: every non-terminal node has out-degree exactly one
in the chain's relation, and no node repeats (rejecting shortcuts, round-trips,
and ambiguous branches). Each kept path is emitted in the four crossmodal
modalities (name/SMILES input × name/SMILES answer), mirroring
``build_acidbase_crossmodal_tasks.py``.

Every row carries non-model-visible audit metadata (``hop_count``, ordered
``witness_iris``, ``witness_ops``, ``source_iri``/``answer_iri``, ``family``,
``modality``) so ``validate_multihop_witness`` can prove hop depth.

Direction semantics (see chebi-acidbase abox):
  X RO_0018034 Y  =>  X is the conjugate acid of Y  =>  Y is the conjugate base
                      of X. Following RO_0018034 repeatedly walks acid -> base.
  X RO_0018033 Y  =>  X is the conjugate base of Y  =>  Y is the conjugate acid
                      of X. Following RO_0018033 repeatedly walks base -> acid.
The witness op label names the relation *requested from the source*, matching
``_WITNESS_OP_TO_PREDICATE`` in ``src/kcp/eval/tasks_tools.py``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ABOX = ROOT / "cartridges" / "chebi-acidbase" / "ontology" / "abox.ttl"
TASKS_ROOT = ROOT / "evals" / "tasks"

OBOINOWL_SYN = URIRef("http://www.geneontology.org/formats/oboInOwl#hasExactSynonym")
SMILES_PROP = URIRef("https://w3id.org/chemrof/smiles_string")
RO_CONJUGATE_BASE_OF = URIRef("http://purl.obolibrary.org/obo/RO_0018033")
RO_CONJUGATE_ACID_OF = URIRef("http://purl.obolibrary.org/obo/RO_0018034")

# (op label used in witness_ops, predicate walked, human word for the question).
DIRECTIONS = {
    "base": (RO_CONJUGATE_ACID_OF, "conjugate_base", "conjugate base"),
    "acid": (RO_CONJUGATE_BASE_OF, "conjugate_acid", "conjugate acid"),
}

# modality key -> (input form, gold form, output hint or None).
MODALITIES = {
    "ii": ("iupac", "name", None),
    "ss": ("smiles", "smiles", None),
    "is": ("iupac", "smiles", "Answer with a SMILES string."),
    "si": ("smiles", "name", "Answer with the IUPAC name."),
}


def load_entity_fields(abox: Path) -> dict[str, dict[str, str | None]]:
    """Preferred label, IUPAC exact synonym, and SMILES per entity IRI."""
    g = Graph()
    g.parse(abox, format="turtle")
    iris = {str(s) for s, _p, _o in g if isinstance(s, URIRef)}
    out: dict[str, dict[str, str | None]] = {}
    for iri in iris:
        subj = URIRef(iri)
        labels = [str(o) for o in g.objects(subj, RDFS.label)]
        syns = [str(o) for o in g.objects(subj, OBOINOWL_SYN)]
        smiles = [str(o) for o in g.objects(subj, SMILES_PROP)]
        out[iri] = {
            "label": labels[0] if labels else None,
            "iupac": syns[0] if syns else None,
            "smiles": smiles[0] if smiles else None,
        }
    return out


def adjacency(abox: Path, predicate: URIRef) -> dict[str, list[str]]:
    g = Graph()
    g.parse(abox, format="turtle")
    adj: dict[str, list[str]] = defaultdict(list)
    for s, _p, o in g.triples((None, predicate, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            adj[str(s)].append(str(o))
    return adj


def forced_paths(adj: dict[str, list[str]], depth: int) -> list[list[str]]:
    """Deterministic simple paths where every non-terminal node has out-degree 1.

    That single-successor rule is what makes "the conjugate base of the conjugate
    base of X" have exactly one answer; it simultaneously rejects ambiguous
    branches. The no-repeat check rejects round-trips/cycles.
    """
    paths: list[list[str]] = []
    for start in sorted(adj):
        path = [start]
        cur = start
        ok = True
        for _ in range(depth):
            nxts = adj.get(cur, [])
            if len(nxts) != 1 or nxts[0] in path:
                ok = False
                break
            cur = nxts[0]
            path.append(cur)
        if ok and len(path) == depth + 1:
            paths.append(path)
    return paths


def display_name(fields: dict[str, str | None] | None) -> str | None:
    if not fields:
        return None
    return fields.get("iupac") or fields.get("label")


def question_text(kind: str, hop_count: int, x: str, hint: str | None) -> str:
    if hop_count == 2:
        q = f"What is the {kind} of the {kind} of {x}?"
    else:
        q = (
            f"Starting from {x}, take the {kind} {hop_count} times in "
            f"succession. What is the final species?"
        )
    return f"{q} {hint}" if hint else q


def to_rows(
    path: list[str],
    *,
    direction: str,
    op_label: str,
    kind: str,
    entities: dict[str, dict[str, str | None]],
) -> list[dict]:
    hop_count = len(path) - 1
    src, ans = path[0], path[-1]
    sf, af = entities.get(src), entities.get(ans)
    src_name, ans_name = display_name(sf), display_name(af)
    src_smiles = (sf or {}).get("smiles")
    ans_smiles = (af or {}).get("smiles")
    short = src.rsplit("_", 1)[-1]
    rows: list[dict] = []
    for mod, (form, gold, hint) in MODALITIES.items():
        x = src_name if form == "iupac" else src_smiles
        if x is None or (gold == "name" and not ans_name) or (
            gold == "smiles" and not ans_smiles
        ):
            continue  # missing modality field; skip this variant
        q = question_text(kind, hop_count, x, hint)
        # Fairness: drop any variant whose question would contain the gold answer
        # word (polyprotic core names such as "diphosphate" recur across the
        # chain). Mirrors multihop_question_fairness_errors in tasks_tools.
        if ans_name and re.search(
            rf"\b{re.escape(ans_name)}\b", q, re.IGNORECASE
        ):
            continue
        expect = (
            {"answer_contains": [ans_name]}
            if gold == "name"
            else {"smiles_equals": [ans_smiles]}
        )
        rows.append(
            {
                "id": f"abmh{hop_count}_{direction}_{short}_{mod}",
                "question": q,
                "expect": expect,
                "tags": ["multi-hop", "acid-base", "conjugate", "crossmodal"],
                "hop_count": hop_count,
                "witness_iris": list(path),
                "witness_ops": [op_label] * hop_count,
                "source_iri": src,
                "answer_iri": ans,
                "family": "mh-ab",
                "modality": mod,
                "input_name": src_name,
                "input_smiles": src_smiles,
                "answer_name": ans_name,
                "answer_smiles": ans_smiles,
            }
        )
    return rows


def build(abox: Path) -> dict[int, list[dict]]:
    entities = load_entity_fields(abox)
    by_depth: dict[int, list[dict]] = {2: [], 3: []}
    for direction, (predicate, op_label, kind) in DIRECTIONS.items():
        adj = adjacency(abox, predicate)
        for depth in (2, 3):
            for path in forced_paths(adj, depth):
                by_depth[depth].extend(
                    to_rows(
                        path,
                        direction=direction,
                        op_label=op_label,
                        kind=kind,
                        entities=entities,
                    )
                )
    return by_depth


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--abox", type=Path, default=DEFAULT_ABOX)
    args = ap.parse_args()

    by_depth = build(args.abox)
    for depth, rows in by_depth.items():
        rows.sort(key=lambda r: r["id"])
        out_dir = TASKS_ROOT / f"acidbase_multihop_{depth}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "tasks.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            fh.write(
                f"# Exact {depth}-hop acid-base conjugate chains from "
                f"{args.abox.name}. Forced unambiguous paths, 4 modalities each.\n"
            )
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        n_paths = len({r["source_iri"] + "|" + r["answer_iri"] for r in rows})
        meta = {
            "domain": f"acidbase_multihop_{depth}",
            "cartridge": "chebi-acidbase",
            "hop_count": depth,
            "n_tasks": len(rows),
            "n_paths": n_paths,
            "modalities": sorted(MODALITIES),
            "families": ["mh-ab"],
            "generator": "scripts/build_acidbase_multihop_tasks.py",
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {len(rows)} tasks ({n_paths} paths) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
