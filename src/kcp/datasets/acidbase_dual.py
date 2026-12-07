"""Build dual-form (IUPAC/name + SMILES) acid–base QA from full ChEBI OWL.

Walks data/chebi.owl once, extracts conjugate restrictions
(RO_0018033 / RO_0018034), and writes data/acidbase_dual.jsonl.

Does not modify tasks.jsonl.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from kcp.paths import REPO_ROOT

CHEBI_IRI_RE = re.compile(r"http://purl\.obolibrary\.org/obo/CHEBI_\d+")
CLASS_START_RE = re.compile(r'<owl:Class\s+rdf:about="(http://purl\.obolibrary\.org/obo/CHEBI_\d+)"')
LABEL_RE = re.compile(r"<rdfs:label>(.*?)</rdfs:label>", re.DOTALL)
SMILES_RE = re.compile(r"<chemrof:smiles_string>(.*?)</chemrof:smiles_string>", re.DOTALL)
DEPRECATED_RE = re.compile(r"<owl:deprecated[^>]*>\s*true\s*</owl:deprecated>", re.IGNORECASE)
ON_PROP_RE = re.compile(r'<owl:onProperty\s+rdf:resource="(http://purl\.obolibrary\.org/obo/RO_001803[34])"')
SOME_VALUES_RE = re.compile(r'<owl:someValuesFrom\s+rdf:resource="(http://purl\.obolibrary\.org/obo/CHEBI_\d+)"')
AXIOM_SOURCE_RE = re.compile(r'<owl:annotatedSource\s+rdf:resource="(http://purl\.obolibrary\.org/obo/CHEBI_\d+)"')
AXIOM_TARGET_RE = re.compile(r"<owl:annotatedTarget>(.*?)</owl:annotatedTarget>", re.DOTALL)
IUPAC_TYPE = "http://purl.obolibrary.org/obo/chebi/IUPAC_NAME"

# subject is_conjugate_base_of X  → ask conjugate acid of subject → answer X
# subject is_conjugate_acid_of Y  → ask conjugate base of subject → answer Y
RO_BASE_OF = "http://purl.obolibrary.org/obo/RO_0018033"
RO_ACID_OF = "http://purl.obolibrary.org/obo/RO_0018034"

DEFAULT_OWL = REPO_ROOT / "data" / "chebi.owl"
DEFAULT_OUT = REPO_ROOT / "data" / "acidbase_dual.jsonl"


@dataclass
class Entity:
    iri: str
    label: str | None = None
    smiles: str | None = None
    deprecated: bool = False
    iupac_names: list[str] = field(default_factory=list)
    # list of (relation_prop, partner_iri)
    conjugates: list[tuple[str, str]] = field(default_factory=list)

    def display_name(self) -> str | None:
        if self.iupac_names:
            return self.iupac_names[0]
        return self.label


def unescape(text: str) -> str:
    return html.unescape(text).strip()


def parse_owl(path: Path) -> dict[str, Entity]:
    entities: dict[str, Entity] = {}
    mode: str | None = None  # "class" | "axiom"
    buf: list[str] = []
    current_iri: str | None = None
    # restriction state within a class
    pending_prop: str | None = None

    def flush_class() -> None:
        nonlocal pending_prop, current_iri
        if current_iri is None:
            return
        block = "".join(buf)
        ent = entities.setdefault(current_iri, Entity(iri=current_iri))
        if DEPRECATED_RE.search(block):
            ent.deprecated = True
        m = LABEL_RE.search(block)
        if m:
            ent.label = unescape(m.group(1))
        m = SMILES_RE.search(block)
        if m:
            ent.smiles = unescape(m.group(1))
        # Walk restrictions line-oriented from buf for ordered prop/value pairs
        pending_prop = None
        for line in buf:
            pm = ON_PROP_RE.search(line)
            if pm:
                pending_prop = pm.group(1)
                continue
            if pending_prop:
                sm = SOME_VALUES_RE.search(line)
                if sm:
                    ent.conjugates.append((pending_prop, sm.group(1)))
                    pending_prop = None
        current_iri = None
        pending_prop = None

    def flush_axiom() -> None:
        block = "".join(buf)
        if IUPAC_TYPE not in block:
            return
        # Prefer exact IUPAC synonyms only (standard ChEBI annotation).
        if "#hasExactSynonym" not in block and "hasExactSynonym" not in block:
            return
        sm = AXIOM_SOURCE_RE.search(block)
        tm = AXIOM_TARGET_RE.search(block)
        if not sm or not tm:
            return
        iri = sm.group(1)
        name = unescape(tm.group(1))
        if not name:
            return
        ent = entities.setdefault(iri, Entity(iri=iri))
        if name not in ent.iupac_names:
            ent.iupac_names.append(name)

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if mode is None:
                cm = CLASS_START_RE.search(line)
                if cm:
                    mode = "class"
                    current_iri = cm.group(1)
                    buf = [line]
                    continue
                if "<owl:Axiom>" in line:
                    mode = "axiom"
                    buf = [line]
                    continue
                continue

            buf.append(line)
            if mode == "class" and "</owl:Class>" in line:
                flush_class()
                mode = None
                buf = []
            elif mode == "axiom" and "</owl:Axiom>" in line:
                flush_axiom()
                mode = None
                buf = []

    return entities


def build_records(entities: dict[str, Entity]) -> tuple[list[dict], dict[str, int]]:
    stats = defaultdict(int)
    records: list[dict] = []
    seen: set[tuple[str, str, str]] = set()  # (input, relation_key, answer)

    for iri, ent in entities.items():
        if not ent.conjugates:
            continue
        if ent.deprecated:
            stats["skip_deprecated"] += len(ent.conjugates)
            continue

        name = ent.display_name()
        smiles = ent.smiles

        for prop, partner_iri in ent.conjugates:
            if prop == RO_BASE_OF:
                relation = "conjugate_acid"
                q_kind = "conjugate acid"
            elif prop == RO_ACID_OF:
                relation = "conjugate_base"
                q_kind = "conjugate base"
            else:
                continue

            key = (iri, relation, partner_iri)
            if key in seen:
                stats["skip_duplicate"] += 1
                continue
            seen.add(key)

            if not smiles:
                stats["skip_no_smiles"] += 1
                continue
            if not name:
                stats["skip_no_name"] += 1
                continue

            partner = entities.get(partner_iri)
            if partner is None or partner.deprecated:
                stats["skip_bad_answer"] += 1
                continue
            # Prefer preferred label for gold answers; fall back to IUPAC name.
            answer_label = partner.label or partner.display_name()
            if not answer_label:
                stats["skip_no_answer_label"] += 1
                continue
            answer_smiles = partner.smiles
            if not answer_smiles:
                stats["skip_no_answer_smiles"] += 1
                continue

            stats["included"] += 1
            idx = stats["included"]
            records.append(
                {
                    "id": f"ab_d{idx:05d}",
                    "relation": relation,
                    "question_iupac": f"What is the {q_kind} of {name}",
                    "question_smiles": f"What is the {q_kind} of {smiles}",
                    "input_iri": iri,
                    "answer_iri": partner_iri,
                    "input_name": name,
                    "input_smiles": smiles,
                    "answer_name": answer_label,
                    "answer_smiles": answer_smiles,
                    "expect": {
                        "answer_contains": [answer_label],
                        "smiles_equals": [answer_smiles],
                        "grounding_iris": [partner_iri],
                    },
                    "tags": ["one-hop", "acid-base", "conjugate", "dual-form"],
                }
            )

    return records, dict(stats)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--owl", type=Path, default=DEFAULT_OWL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    if not args.owl.is_file():
        print(f"OWL not found: {args.owl}", file=sys.stderr)
        return 1

    print(f"Parsing {args.owl} ...", flush=True)
    entities = parse_owl(args.owl)
    n_conj = sum(1 for e in entities.values() if e.conjugates)
    print(
        f"Entities: {len(entities):,}  with conjugate restrictions: {n_conj:,}",
        flush=True,
    )

    records, stats = build_records(entities)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        fh.write(
            "# Dual-form acid-base QA from full ChEBI conjugate restrictions "
            "(IUPAC/name + SMILES). Does not replace tasks.jsonl.\n"
        )
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records):,} records → {args.out}")
    print("Summary:")
    for k in (
        "included",
        "skip_no_smiles",
        "skip_no_name",
        "skip_no_answer_smiles",
        "skip_deprecated",
        "skip_bad_answer",
        "skip_no_answer_label",
        "skip_duplicate",
    ):
        print(f"  {k}: {stats.get(k, 0):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
