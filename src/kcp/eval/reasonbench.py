"""Reasoner microbenchmark (B-E3): labelled entailments without an LLM."""

from __future__ import annotations

import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kcp.eval.paths import cartridge_path
from kcp.manifest import load_cartridge
from kcp.reasoner import check_subsumption, classify_cartridge
from kcp.store import KcpStore

_HIERARCHY_SPARQL = """
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?child ?parent WHERE {
  ?child rdfs:subClassOf ?parent .
  FILTER(isIRI(?child) && isIRI(?parent))
}
"""


@dataclass
class EntailmentItem:
    id: str
    sub: str
    sup: str
    label: str  # "positive" | "negative"
    entailed: bool | None = None
    latency_s: float = 0.0
    correct: bool = False
    reasoner: str = ""
    error: str | None = None


@dataclass
class ReasonbenchSummary:
    cartridge_id: str
    reasoner: str
    n: int = 0
    n_positive: int = 0
    n_negative: int = 0
    accuracy: float = 0.0
    precision_on_positives: float | None = None
    latency_p50_s: float = 0.0
    latency_p95_s: float = 0.0
    materialization_s: float | None = None
    available_reasoners: list[str] = field(default_factory=list)
    seed: int = 0
    items: list[dict[str, Any]] = field(default_factory=list)


def _iri(binding: dict[str, Any] | None) -> str | None:
    if not binding:
        return None
    return binding.get("value")


def load_named_hierarchy(store: KcpStore) -> dict[str, set[str]]:
    """parent -> direct children."""
    children: dict[str, set[str]] = defaultdict(set)
    for row in store.query(_HIERARCHY_SPARQL).bindings:
        child = _iri(row.get("child"))
        parent = _iri(row.get("parent"))
        if child and parent and child != parent:
            children[parent].add(child)
    return children


def transitive_ancestors(children: dict[str, set[str]]) -> dict[str, set[str]]:
    """child -> all ancestors via BFS on inverted edges."""
    parents: dict[str, set[str]] = defaultdict(set)
    for parent, kids in children.items():
        for kid in kids:
            parents[kid].add(parent)
    ancestors: dict[str, set[str]] = {}
    for node in set(parents) | set(children):
        seen: set[str] = set()
        q = list(parents.get(node, ()))
        while q:
            p = q.pop()
            if p in seen:
                continue
            seen.add(p)
            q.extend(parents.get(p, ()))
        ancestors[node] = seen
    return ancestors


def generate_entailments(
    store: KcpStore,
    *,
    n_positive: int = 20,
    n_negative: int = 20,
    seed: int = 0,
) -> list[EntailmentItem]:
    children = load_named_hierarchy(store)
    ancestors = transitive_ancestors(children)
    positives: list[tuple[str, str]] = []
    for child, ancs in ancestors.items():
        for anc in ancs:
            positives.append((child, anc))
    positives.sort()

    negatives: list[tuple[str, str]] = []
    for parent, kids in children.items():
        kids_l = sorted(kids)
        for i, a in enumerate(kids_l):
            for b in kids_l[i + 1 :]:
                # Sibling / cousin-style hard negatives: not subsumed either way.
                if b not in ancestors.get(a, ()) and a not in ancestors.get(b, ()):
                    negatives.append((a, b))
                    negatives.append((b, a))
    negatives.sort()

    rng = random.Random(seed)

    def _sample(pool: list[tuple[str, str]], k: int) -> list[tuple[str, str]]:
        if not pool:
            return []
        if len(pool) <= k:
            return list(pool)
        return rng.sample(pool, k)

    items: list[EntailmentItem] = []
    for i, (sub, sup) in enumerate(_sample(positives, n_positive)):
        items.append(
            EntailmentItem(
                id=f"pos_{i:03d}", sub=sub, sup=sup, label="positive"
            )
        )
    for i, (sub, sup) in enumerate(_sample(negatives, n_negative)):
        items.append(
            EntailmentItem(
                id=f"neg_{i:03d}", sub=sub, sup=sup, label="negative"
            )
        )
    return items


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    idx = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return ys[idx]


def probe_available_reasoners() -> list[str]:
    """Report reasoners the runtime can actually invoke."""
    available: list[str] = []
    try:
        import owlready2  # noqa: F401

        available.append("HermiT")
    except ImportError:
        pass
    # ELK is declared in manifests but not wired as a separate backend today.
    return available


def run_reasonbench(
    cartridge_id: str,
    *,
    n_positive: int = 20,
    n_negative: int = 20,
    seed: int = 0,
    cartridge: str | Path | None = None,
) -> ReasonbenchSummary:
    cart_path = cartridge or cartridge_path(cartridge_id)
    loaded = load_cartridge(cart_path)
    store = KcpStore.from_cartridge(loaded)
    items = generate_entailments(
        store, n_positive=n_positive, n_negative=n_negative, seed=seed
    )
    available = probe_available_reasoners()
    reasoner = available[0] if available else "none"

    t_mat0 = time.perf_counter()
    classify_cartridge(loaded)
    materialization_s = time.perf_counter() - t_mat0

    for item in items:
        item.reasoner = reasoner
        t0 = time.perf_counter()
        try:
            entailed, _ = check_subsumption(loaded, item.sub, item.sup)
            item.entailed = bool(entailed)
        except Exception as exc:  # noqa: BLE001
            item.error = str(exc)
            item.entailed = None
        item.latency_s = time.perf_counter() - t0
        expect = item.label == "positive"
        item.correct = item.entailed is not None and item.entailed is expect

    latencies = [i.latency_s for i in items]
    n = len(items)
    n_pos = sum(1 for i in items if i.label == "positive")
    n_neg = sum(1 for i in items if i.label == "negative")
    correct = sum(1 for i in items if i.correct)
    # Precision on positives: among predicted entailed, how many are true positives.
    predicted_pos = [i for i in items if i.entailed is True]
    true_pos = [i for i in predicted_pos if i.label == "positive"]
    prec = (len(true_pos) / len(predicted_pos)) if predicted_pos else None

    return ReasonbenchSummary(
        cartridge_id=str(loaded.manifest.id),
        reasoner=reasoner,
        n=n,
        n_positive=n_pos,
        n_negative=n_neg,
        accuracy=(correct / n) if n else 0.0,
        precision_on_positives=prec,
        latency_p50_s=_percentile(latencies, 50),
        latency_p95_s=_percentile(latencies, 95),
        materialization_s=materialization_s,
        available_reasoners=available,
        seed=seed,
        items=[asdict(i) for i in items],
    )


def summary_to_records(summary: ReasonbenchSummary) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in summary.items:
        rows.append(
            {
                "task_id": item["id"],
                "domain": summary.cartridge_id,
                "access_mode": "reasonbench",
                "correct": item["correct"],
                "tags": [item["label"], "reasonbench"],
                "extra": {
                    **item,
                    "reasoner": summary.reasoner,
                    "materialization_s": summary.materialization_s,
                },
            }
        )
    return rows
