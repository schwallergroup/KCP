"""Generate exact multi-hop rxclass hierarchy task suites.

Walks the clean single-parent ``rdfs:subClassOf`` tree in
``cartridges/rxclass-core/ontology/tbox.owl`` (Turtle) to build:

* 80 exact two-hop tasks: a tier-4 reaction class to its tier-2 family ancestor.
* 80 exact three-hop tasks: tier-5 -> tier-2 and tier-6 -> tier-3 ancestors.

Each selected leaf yields one task in a balanced rotation of three forms:
boolean-positive ("is X a kind of <true ancestor>?" -> yes), boolean-negative
("is X a kind of <plausible foil family>?" -> no), and forced-choice ("is the
typical classification <true ancestor> or <foil>?"). Foils are same-tier classes
that are not ancestors of the leaf, ranked by token overlap with the leaf so they
are confusable siblings/cousins. Underrepresented branches (coupling, acylation,
O-arylation, named rearrangements) are prioritized.

Gold answers are chemistry strings (yes/no or a family label), never codes.
Every row stores non-model-visible audit metadata (``hop_count``, ordered
``witness_iris``, ``witness_ops``, ``source_iri``/``answer_iri``, ``family``,
``modality``) and ``endpoint_in_prompt`` so the fairness validator knows the
family label is shown by design. Rows are kept only if they pass
``validate_task_suite`` (witness + fairness) against the cartridge store.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from kcp.datasets.validate import validate_task_suite
from kcp.manifest import load_cartridge
from kcp.paths import REPO_ROOT
from kcp.store import KcpStore

CART_DIR = REPO_ROOT / "cartridges" / "rxclass-core"
DEFAULT_TBOX = CART_DIR / "ontology" / "tbox.owl"
TASKS_ROOT = REPO_ROOT / "evals" / "tasks"

TARGET_BRANCH_HINTS = ("coupl", "acylation", "arylation", "rearrang")
FORMS = ("bool-pos", "bool-neg", "choice")
_STOP = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "and",
        "or",
        "with",
        "to",
        "in",
        "for",
        "from",
        "by",
        "via",
        "reaction",
        "reactions",
        "type",
        "using",
        "into",
    }
)


def code_of(iri: str) -> str:
    return iri.rsplit("#", 1)[-1][2:].replace("_", ".")  # strip "C_"


def tier_of(iri: str) -> int:
    return code_of(iri).count(".") + 1


def load_tree(tbox: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Return (label_of, parent_of) over named rxclass classes."""
    g = Graph()
    g.parse(tbox, format="turtle")
    label_of: dict[str, str] = {}
    for s, _p, o in g.triples((None, RDFS.label, None)):
        if isinstance(s, URIRef):
            label_of[str(s)] = str(o)
    parent_of: dict[str, str] = {}
    for s, _p, o in g.triples((None, RDFS.subClassOf, None)):
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            parent_of[str(s)] = str(o)
    return label_of, parent_of


def ancestors(iri: str, parent_of: dict[str, str]) -> list[str]:
    """Ordered ancestor chain [parent, grandparent, ...] up to the root."""
    chain: list[str] = []
    cur = iri
    seen = {iri}
    while cur in parent_of:
        cur = parent_of[cur]
        if cur in seen:
            break
        seen.add(cur)
        chain.append(cur)
    return chain


def is_usable(label: str | None) -> bool:
    if not label:
        return False
    low = label.lower()
    return not low.startswith("cond:") and low not in {"other"} and "conflict" not in low


def tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t and t not in _STOP}


def pick_foil(
    leaf: str,
    gold_anc: str,
    tier: int,
    *,
    label_of: dict[str, str],
    parent_of: dict[str, str],
    by_tier: dict[int, list[str]],
) -> str | None:
    """Most confusable same-tier class that is not an ancestor of the leaf."""
    anc = set(ancestors(leaf, parent_of)) | {leaf, gold_anc}
    leaf_tok = tokens(label_of.get(leaf, ""))
    best_key: tuple[int, str] | None = None  # (-overlap, code): most overlap wins
    best_iri: str | None = None
    for cand in by_tier.get(tier, ()):
        if cand in anc or not is_usable(label_of.get(cand)):
            continue
        key = (-len(leaf_tok & tokens(label_of[cand])), code_of(cand))
        if best_key is None or key < best_key:
            best_key, best_iri = key, cand
    return best_iri


def build_row(
    leaf: str,
    hop_count: int,
    form: str,
    *,
    label_of: dict[str, str],
    parent_of: dict[str, str],
    by_tier: dict[int, list[str]],
) -> dict | None:
    chain = ancestors(leaf, parent_of)
    if len(chain) < hop_count:
        return None
    witness = [leaf] + chain[:hop_count]
    gold_anc = witness[-1]
    if not all(is_usable(label_of.get(i)) for i in (leaf, gold_anc)):
        return None
    leaf_label = label_of[leaf]
    gold_label = label_of[gold_anc]
    anc_tier = tier_of(gold_anc)
    foil = pick_foil(
        leaf,
        gold_anc,
        anc_tier,
        label_of=label_of,
        parent_of=parent_of,
        by_tier=by_tier,
    )
    if form in {"bool-neg", "choice"} and foil is None:
        return None
    foil_label = label_of.get(foil or "", "")

    base = {
        "tags": ["multi-hop", "rxclass", "hierarchy"],
        "hop_count": hop_count,
        "witness_iris": list(witness),
        "witness_ops": ["subclass"] * hop_count,
        "source_iri": leaf,
        "answer_iri": gold_anc,
        "endpoint_in_prompt": True,
    }
    if form == "bool-pos":
        return {
            "id": f"rxcmh{hop_count}_bool_{code_of(leaf).replace('.', '_')}",
            "question": f"Is the reaction '{leaf_label}' a kind of {gold_label}?",
            "expect": {"answer_contains": ["yes"]},
            "family": "mh-rx-bool-pos",
            "modality": "boolean",
            **base,
        }
    if form == "bool-neg":
        return {
            "id": f"rxcmh{hop_count}_boolneg_{code_of(leaf).replace('.', '_')}",
            "question": f"Is the reaction '{leaf_label}' a kind of {foil_label}?",
            "expect": {"answer_contains": ["no"]},
            "family": "mh-rx-bool-neg",
            "modality": "boolean",
            "foil_iri": foil,
            **base,
        }
    # forced choice: reuse the f4 "typical classification" phrasing the grader parses
    return {
        "id": f"rxcmh{hop_count}_choice_{code_of(leaf).replace('.', '_')}",
        "question": (f"For the reaction '{leaf_label}', is the typical classification {gold_label} or {foil_label}?"),
        "expect": {"answer_contains": [gold_label]},
        "family": "mh-rx-choice",
        "modality": "choice",
        "foil_iri": foil,
        **base,
    }


def candidate_leaves(
    hop_count: int,
    *,
    label_of: dict[str, str],
    parent_of: dict[str, str],
) -> list[str]:
    """Structurally eligible leaves, target branches first, then by code."""
    if hop_count == 2:
        leaf_tiers = {4}
    else:
        leaf_tiers = {5, 6}
    out: list[str] = []
    for iri, label in label_of.items():
        if tier_of(iri) not in leaf_tiers or not is_usable(label):
            continue
        chain = ancestors(iri, parent_of)
        if len(chain) < hop_count:
            continue
        gold_anc = chain[hop_count - 1]
        if not is_usable(label_of.get(gold_anc)):
            continue
        root = chain[-1]
        root_label = (label_of.get(root) or "").lower()
        target = any(h in root_label for h in TARGET_BRANCH_HINTS)
        out.append((0 if target else 1, code_of(iri), iri))
    out.sort()
    return [iri for _t, _c, iri in out]


def build_suite(
    hop_count: int,
    n_target: int,
    *,
    label_of: dict[str, str],
    parent_of: dict[str, str],
    by_tier: dict[int, list[str]],
    store: KcpStore,
) -> list[dict]:
    """Balanced, validated selection of exactly up to n_target tasks."""
    leaves = candidate_leaves(hop_count, label_of=label_of, parent_of=parent_of)
    rows: list[dict] = []
    counts = dict.fromkeys(FORMS, 0)
    for leaf in leaves:
        if len(rows) >= n_target:
            break
        # choose the least-used form that yields a valid row for this leaf
        for form in sorted(FORMS, key=lambda f: (counts[f], f)):
            row = build_row(
                leaf,
                hop_count,
                form,
                label_of=label_of,
                parent_of=parent_of,
                by_tier=by_tier,
            )
            if row is None:
                continue
            if validate_task_suite([row], store=store, fair_questions=True):
                continue
            rows.append(row)
            counts[form] += 1
            break
    rows.sort(key=lambda r: r["id"])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tbox", type=Path, default=DEFAULT_TBOX)
    ap.add_argument("--n", type=int, default=80, help="tasks per hop depth")
    args = ap.parse_args()

    label_of, parent_of = load_tree(args.tbox)
    by_tier: dict[int, list[str]] = {}
    for iri in label_of:
        by_tier.setdefault(tier_of(iri), []).append(iri)
    for t in by_tier:
        by_tier[t].sort(key=code_of)

    store = KcpStore.from_cartridge(load_cartridge(CART_DIR))

    out_dir = TASKS_ROOT / "rxclass_multihop"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    per_hop: dict[int, list[dict]] = {}
    for hop_count in (2, 3):
        rows = build_suite(
            hop_count,
            args.n,
            label_of=label_of,
            parent_of=parent_of,
            by_tier=by_tier,
            store=store,
        )
        per_hop[hop_count] = rows
        all_rows.extend(rows)

    out = out_dir / "tasks.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        fh.write(
            "# Exact multi-hop rxclass hierarchy tasks (subClassOf chains). "
            "2-hop: tier4->tier2; 3-hop: tier5/6->tier2/3. Balanced "
            "bool-pos/bool-neg/choice with confusable same-tier foils.\n"
        )
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def fam_counts(rows: list[dict]) -> dict[str, int]:
        c: dict[str, int] = {}
        for r in rows:
            c[r["family"]] = c.get(r["family"], 0) + 1
        return c

    meta = {
        "domain": "rxclass_multihop",
        "cartridge": "rxclass-core",
        "generator": "scripts/build_rxclass_multihop_tasks.py",
        "n_tasks": len(all_rows),
        "n_2hop": len(per_hop[2]),
        "n_3hop": len(per_hop[3]),
        "families_2hop": fam_counts(per_hop[2]),
        "families_3hop": fam_counts(per_hop[3]),
        "target_branch_hints": list(TARGET_BRANCH_HINTS),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(all_rows)} tasks -> {out}")
    print(f"  2-hop: {len(per_hop[2])} {fam_counts(per_hop[2])}")
    print(f"  3-hop: {len(per_hop[3])} {fam_counts(per_hop[3])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
