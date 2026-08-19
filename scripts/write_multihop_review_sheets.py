#!/usr/bin/env python3
"""Write human chemistry-review sheets for the multi-hop suites.

Emits one markdown table per suite under project_notes/human_verify/ so a chemist
can mark each row keep/drop before the live run. Columns show only what a
reviewer needs: id, hop, family/modality, the model-visible question, the gold,
and the readable witness chain (labels) for verification. Non-model-visible.
"""

from __future__ import annotations

import json
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "evals" / "tasks"
OUT = ROOT / "project_notes" / "human_verify"

SUITES = {
    "acidbase_multihop": {
        "dirs": ["acidbase_multihop_2", "acidbase_multihop_3"],
        "cartridge": "chebi-acidbase",
    },
    "rxclass_multihop": {
        "dirs": ["rxclass_multihop"],
        "cartridge": "rxclass-core",
    },
}


def labels_for(cartridge: str) -> dict[str, str]:
    g = Graph()
    tbox = ROOT / "cartridges" / cartridge / "ontology" / "tbox.owl"
    abox = ROOT / "cartridges" / cartridge / "ontology" / "abox.ttl"
    for p in (tbox, abox):
        if p.exists():
            g.parse(p, format="turtle")
    return {str(s): str(o) for s, _p, o in g.triples((None, RDFS.label, None))
            if isinstance(s, URIRef)}


def load(dirname: str) -> list[dict]:
    path = TASKS / dirname / "tasks.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def gold_str(task: dict) -> str:
    exp = task.get("expect") or {}
    if "answer_contains" in exp:
        return ", ".join(exp["answer_contains"])
    if "smiles_equals" in exp:
        return "SMILES:" + ", ".join(exp["smiles_equals"])
    return ""


def chain_str(task: dict, labels: dict[str, str]) -> str:
    return " -> ".join(
        labels.get(iri, iri.rsplit("#", 1)[-1].rsplit("_", 1)[-1])
        for iri in task.get("witness_iris") or []
    )


def sheet(name: str, cfg: dict) -> str:
    labels = labels_for(cfg["cartridge"])
    rows: list[dict] = []
    for d in cfg["dirs"]:
        rows.extend(load(d))
    lines = [
        f"# {name} candidates review",
        "",
        f"Cartridge: `{cfg['cartridge']}`. {len(rows)} rows. Mark **verdict** "
        "keep/drop per row; questions are already witness- and fairness-validated "
        "(`validate_task_suite`, `fair_questions=True`). Review here is for "
        "chemical coherence / readability only. Witness chain is non-model-visible.",
        "",
        "| id | verdict | hop | family | modality | question | gold | witness chain (labels) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: r["id"]):
        q = str(r["question"]).replace("|", "\\|")
        gold = gold_str(r).replace("|", "\\|")
        chain = chain_str(r, labels).replace("|", "\\|")
        lines.append(
            f"| `{r['id']}` |  | {r.get('hop_count','')} | {r.get('family','')} | "
            f"{r.get('modality','')} | {q} | {gold} | {chain} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, cfg in SUITES.items():
        path = OUT / f"{name}_candidates_review.md"
        path.write_text(sheet(name, cfg), encoding="utf-8")
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
