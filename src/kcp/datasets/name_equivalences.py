"""Extract chemical-name equivalence classes for the acid-base sample from ChEBI.

Grading answers by one gold string measures nomenclature agreement, not
chemistry: ChEBI lists `oxonium`, `aquahydrogen(1+)`, `oxidanium` and
`trihydridooxygen(1+)` for the same entity, and only one of them ever scored.
This writes, for every entity the acid-base suites ask about, every name ChEBI
attests plus its structure keys, so a grader can compare identities instead.

The table is deliberately built from full `data/chebi.owl` rather than from
`cartridges/chebi-acidbase/`. The cartridge keeps a trimmed synonym set, so
sourcing equivalences from it would credit the cartridge arm for vocabulary the
closed-book arm was never given. ChEBI at large is neutral between arms.

Streams the 774MB file once, buffering only the classes we need.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from kcp.paths import REPO_ROOT

DEFAULT_OWL = REPO_ROOT / "data" / "chebi.owl"
DEFAULT_OUT = REPO_ROOT / "evals" / "tasks" / "acidbase" / "name_equivalences.json"
SUITES = ("acidbase_ii", "acidbase_ss", "acidbase_is", "acidbase_si")

CLASS_START_RE = re.compile(r'<owl:Class\s+rdf:about="(http://purl\.obolibrary\.org/obo/CHEBI_\d+)"')
LABEL_RE = re.compile(r"<rdfs:label>(.*?)</rdfs:label>", re.DOTALL)
EXACT_SYN_RE = re.compile(r"<oboInOwl:hasExactSynonym>(.*?)</oboInOwl:hasExactSynonym>", re.DOTALL)
RELATED_SYN_RE = re.compile(r"<oboInOwl:hasRelatedSynonym>(.*?)</oboInOwl:hasRelatedSynonym>", re.DOTALL)
SMILES_RE = re.compile(r"<chemrof:smiles_string>(.*?)</chemrof:smiles_string>", re.DOTALL)
INCHIKEY_RE = re.compile(r"<chemrof:inchi_key_string>(.*?)</chemrof:inchi_key_string>", re.DOTALL)
FORMULA_RE = re.compile(
    r"<chemrof:generalized_empirical_formula>(.*?)"
    r"</chemrof:generalized_empirical_formula>",
    re.DOTALL,
)


def unescape(text: str) -> str:
    return html.unescape(text).strip()


def seed_iris(tasks_root: Path) -> set[str]:
    """Every entity the acid-base suites use as a question input or as gold."""
    iris: set[str] = set()
    for suite in SUITES:
        path = tasks_root / suite / "tasks.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            row = json.loads(line)
            for key in ("input_iri", "answer_iri"):
                value = str(row.get(key) or "").strip()
                if value:
                    iris.add(value)
    return iris


def extract(owl: Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    buf: list[str] = []
    current: str | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        block = "".join(buf)
        label_m = LABEL_RE.search(block)
        smiles_m = SMILES_RE.search(block)
        key_m = INCHIKEY_RE.search(block)
        formula_m = FORMULA_RE.search(block)
        out[current] = {
            "label": unescape(label_m.group(1)) if label_m else None,
            "exact_synonyms": [unescape(x) for x in EXACT_SYN_RE.findall(block)],
            "related_synonyms": [unescape(x) for x in RELATED_SYN_RE.findall(block)],
            "smiles": unescape(smiles_m.group(1)) if smiles_m else None,
            "inchikey": unescape(key_m.group(1)) if key_m else None,
            "formula": unescape(formula_m.group(1)) if formula_m else None,
        }
        current = None

    with owl.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if current is None:
                match = CLASS_START_RE.search(line)
                # Only buffer the ~100 classes we need; everything else is a
                # cheap regex miss, which keeps the full-file pass quick.
                if match and match.group(1) in wanted:
                    current = match.group(1)
                    buf = [line]
                continue
            buf.append(line)
            if "</owl:Class>" in line:
                flush()
                buf = []

    return out


def collisions(table: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Names claimed by more than one entity, ignoring tier.

    Recorded for auditing only. Most are resolvable by precedence: a name that
    is one entity's `rdfs:label` and another's loose related synonym belongs to
    the first. `NameResolver` applies that precedence; names that stay tied
    within a tier (`pyrophosphate`, both a related synonym of diphosphoric acid
    and of diphosphate(4-)) are genuinely ambiguous and must never resolve.
    """
    owners: dict[str, set[str]] = defaultdict(set)
    for iri, fields in table.items():
        for name in all_names(fields):
            owners[name.strip().lower()].add(iri)
    return {n: sorted(v) for n, v in owners.items() if len(v) > 1}


def all_names(fields: dict[str, Any]) -> list[str]:
    names = [fields.get("label")]
    names.extend(fields.get("exact_synonyms") or [])
    names.extend(fields.get("related_synonyms") or [])
    return [n for n in names if n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--owl", type=Path, default=DEFAULT_OWL)
    ap.add_argument("--tasks-root", type=Path, default=REPO_ROOT / "evals" / "tasks")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    wanted = seed_iris(args.tasks_root)
    if not wanted:
        raise SystemExit("no seed IRIs found in the acid-base task suites")
    print(f"seed entities from task suites: {len(wanted)}", flush=True)

    if not args.owl.is_file():
        raise SystemExit(f"missing ChEBI OWL: {args.owl}")
    print(f"streaming {args.owl} ({args.owl.stat().st_size / 1e6:.0f} MB)...", flush=True)
    table = extract(args.owl, wanted)

    missing = sorted(wanted - set(table))
    dup = collisions(table)
    n_names = sum(len(all_names(f)) for f in table.values())
    with_key = sum(1 for f in table.values() if f.get("inchikey"))
    with_smiles = sum(1 for f in table.values() if f.get("smiles"))

    payload = {
        "source": str(args.owl.relative_to(REPO_ROOT)),
        "note": (
            "Equivalence classes for acid-base grading, from full ChEBI so the "
            "table is neutral between closed-book, flat-RAG and cartridge arms."
        ),
        "n_entities": len(table),
        "n_names": n_names,
        "missing_iris": missing,
        "ambiguous_names": dup,
        "entities": table,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), "utf-8")

    print(f"entities resolved      : {len(table)}/{len(wanted)}")
    print(f"names collected        : {n_names}")
    print(f"with InChIKey          : {with_key}")
    print(f"with SMILES            : {with_smiles}")
    print(f"names claimed by >1 entity: {len(dup)} (resolved by tier precedence)")
    if missing:
        print(f"MISSING from ChEBI     : {missing[:6]}")
    print(f"wrote {args.out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
