"""Write four modality task suites from the fixed crossmodal sample.

Keeps the IDs in evals/tasks/acidbase/crossmodal_sample_ids.json. Question
text is a simple conjugate prompt; name gold is the partner IUPAC from the
rebuilt chebi-acidbase abox (preferred label if no IUPAC). Same-form suites
have no output hint; cross-form suites add one short hint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from kcp.paths import REPO_ROOT

DEFAULT_DUAL = REPO_ROOT / "data" / "acidbase_dual.jsonl"
DEFAULT_IDS = REPO_ROOT / "evals" / "tasks" / "acidbase" / "crossmodal_sample_ids.json"
DEFAULT_ABOX = REPO_ROOT / "cartridges" / "chebi-acidbase" / "ontology" / "abox.ttl"
TASKS_ROOT = REPO_ROOT / "evals" / "tasks"
OBOINOWL_SYN = URIRef("http://www.geneontology.org/formats/oboInOwl#hasExactSynonym")
SMILES_PROP = URIRef("https://w3id.org/chemrof/smiles_string")

MODALITIES = {
    "acidbase_ii": {
        "form": "iupac",
        "gold": "name",
        "hint": None,
        "comment": "# Q: IUPAC name  A: partner IUPAC (same form, no output hint)",
    },
    "acidbase_ss": {
        "form": "smiles",
        "gold": "smiles",
        "hint": None,
        "comment": "# Q: SMILES  A: partner SMILES (same form, no output hint)",
    },
    "acidbase_is": {
        "form": "iupac",
        "gold": "smiles",
        "hint": "Answer with a SMILES string.",
        "comment": "# Q: IUPAC name  A: SMILES",
    },
    "acidbase_si": {
        "form": "smiles",
        "gold": "name",
        "hint": "Answer with the IUPAC name.",
        "comment": "# Q: SMILES  A: IUPAC name",
    },
}


def load_dual(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        row = json.loads(text)
        rows[row["id"]] = row
    return rows


def load_entity_fields(abox: Path) -> dict[str, dict[str, str | None]]:
    g = Graph()
    g.parse(abox, format="turtle")
    iris = {str(s) for s, _p, _o in g.triples((None, None, None)) if isinstance(s, URIRef)}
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


def display_name(fields: dict[str, str | None] | None, fallback: str) -> str:
    if not fields:
        return fallback
    return fields.get("iupac") or fields.get("label") or fallback


def to_task(
    src: dict,
    *,
    form: str,
    gold: str,
    hint: str | None,
    entities: dict[str, dict[str, str | None]],
) -> dict:
    inp = entities.get(src["input_iri"])
    ans = entities.get(src["answer_iri"])
    input_iupac = display_name(inp, src["input_name"])
    answer_iupac = display_name(ans, src["answer_name"])
    input_smiles = (inp or {}).get("smiles") or src["input_smiles"]
    answer_smiles = (ans or {}).get("smiles") or src["answer_smiles"]
    q_kind = "conjugate acid" if src.get("relation") == "conjugate_acid" else "conjugate base"
    x = input_iupac if form == "iupac" else input_smiles
    question = f"What is the {q_kind} of {x}?"
    if hint:
        question = f"{question} {hint}"
    if gold == "name":
        expect = {"answer_contains": [answer_iupac]}
    else:
        expect = {"smiles_equals": [answer_smiles]}
    return {
        "id": src["id"],
        "question": question,
        "expect": expect,
        "tags": ["one-hop", "acid-base", "conjugate", "crossmodal"],
        "input_iri": src["input_iri"],
        "answer_iri": src["answer_iri"],
        "input_name": input_iupac,
        "input_smiles": input_smiles,
        "answer_name": answer_iupac,
        "answer_smiles": answer_smiles,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dual", type=Path, default=DEFAULT_DUAL)
    ap.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    ap.add_argument("--abox", type=Path, default=DEFAULT_ABOX)
    args = ap.parse_args()

    spec = json.loads(args.ids.read_text(encoding="utf-8"))
    ids: list[str] = spec["ids"]
    dual = load_dual(args.dual)
    missing = [i for i in ids if i not in dual]
    if missing:
        raise SystemExit(f"sample ids not in dual dataset: {missing[:8]}")
    sample = [dual[i] for i in ids]
    entities = load_entity_fields(args.abox)
    n = len(sample)

    for domain, moda in MODALITIES.items():
        out_dir = TASKS_ROOT / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "tasks.jsonl"
        with out.open("w", encoding="utf-8") as fh:
            fh.write(moda["comment"] + "\n")
            fh.write(
                f"# Fixed sample {n} ids from {args.ids.name} "
                f"(seed={spec.get('seed')}). Gold from chebi-acidbase abox.\n"
            )
            for src in sample:
                row = to_task(
                    src,
                    form=moda["form"],
                    gold=moda["gold"],
                    hint=moda["hint"],
                    entities=entities,
                )
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {n} → {out}")

    print(f"sample ids (unchanged) → {args.ids}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
