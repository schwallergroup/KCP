"""IRI-grounding analysis.

``retrieved_iris`` is the model's *self-declared* grounding citation (from its final
JSON), not scraped from tool results. Since tool_trace stores the model's SPARQL *args*
(not returned payloads), we measure grounding **faithfulness** = did the model cite IRIs
it actually referenced in its own graph_query SPARQL. We also report citation shape/
namespace validity and which predicates the model used (e.g. RO_0018033 "is conjugate
base of" vs RO_0018034 "is conjugate acid of").
"""

from __future__ import annotations

import csv
import re
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kcp.bench.figures import style as mpf
from kcp.bench.traces.load import Trace
from kcp.bench.traces.viz import get_plt, save

# A well-formed IRI we recognize: http(s) URL. We further bucket by namespace.
_IRI_RE = re.compile(r"https?://[^\s\"'<>]+")
# obo short ids inside URLs or CURIEs, e.g. CHEBI_29340, RO_0018033, BFO_0000050
_OBO_ID_RE = re.compile(r"\b([A-Z]{2,6})_(\d{3,})\b")
# full <...> IRIs inside SPARQL
_ANGLE_IRI_RE = re.compile(r"<([^>]+)>")
# prefixed predicates like rdfs:label, oboInOwl:hasExactSynonym, chemrof:smiles_string
_CURIE_RE = re.compile(r"\b([a-zA-Z][\w]*):([A-Za-z]\w+)\b")

# Namespaces treated as predicates rather than entities (obo prefix -> is-predicate).
_PREDICATE_OBO_PREFIXES = {"RO", "BFO"}
_CURIE_PRED_PREFIXES = {"rdfs", "rdf", "owl", "oboInOwl", "chemrof", "rxc", "skos"}

# Human-readable predicate names for the common acidbase relations.
PREDICATE_LABELS = {
    "RO_0018033": "is conjugate base of",
    "RO_0018034": "is conjugate acid of",
}


def canon(iri: str) -> str:
    """Canonical id = obo short id if present, else the last path/# segment."""
    m = _OBO_ID_RE.search(iri)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return re.split(r"[/#]", iri.rstrip("/#"))[-1] or iri


def classify_iri(iri: str) -> str:
    if not _IRI_RE.fullmatch(iri.strip()):
        return "malformed"
    m = _OBO_ID_RE.search(iri)
    if m:
        pref = m.group(1)
        if pref == "CHEBI":
            return "chebi"
        if pref in _PREDICATE_OBO_PREFIXES:
            return "obo_predicate"
        return f"obo_{pref.lower()}"
    if "rxclass" in iri or "/rxc" in iri:
        return "rxclass"
    return "other_http"


def parse_sparql(sparql: str) -> tuple[set[str], Counter]:
    """Return (entity_ids, predicate_uses) referenced in one SPARQL string."""
    entities: set[str] = set()
    predicates: Counter = Counter()
    for iri in _ANGLE_IRI_RE.findall(sparql):
        m = _OBO_ID_RE.search(iri)
        if m:
            pref, cid = m.group(1), f"{m.group(1)}_{m.group(2)}"
            if pref == "CHEBI":
                entities.add(cid)
            elif pref in _PREDICATE_OBO_PREFIXES:
                predicates[cid] += 1
            else:
                # unknown obo prefix used as full IRI: treat position-agnostically as entity
                entities.add(cid)
    for pref, local in _CURIE_RE.findall(sparql):
        if pref in _CURIE_PRED_PREFIXES:
            predicates[f"{pref}:{local}"] += 1
    return entities, predicates


@dataclass
class GroundingStats:
    n_traces: int = 0
    cited_counts: list[int] = field(default_factory=list)
    ns_breakdown: Counter = field(default_factory=Counter)  # namespace -> cited-IRI count
    n_cited_total: int = 0
    n_cited_valid: int = 0
    predicate_use: Counter = field(default_factory=Counter)  # predicate -> occurrences
    faithfulness: list[float] = field(default_factory=list)  # per-item (items with cites + a query)
    n_faithful_eligible: int = 0
    n_items_any_cite: int = 0
    n_items_all_faithful: int = 0


def compute(traces: Sequence[Trace]) -> GroundingStats:
    gs = GroundingStats()
    for tr in traces:
        gs.n_traces += 1
        cited = tr.retrieved_iris
        gs.cited_counts.append(len(cited))
        cited_canon = {canon(x) for x in cited}
        for iri in cited:
            ns = classify_iri(iri)
            gs.ns_breakdown[ns] += 1
            gs.n_cited_total += 1
            if ns != "malformed":
                gs.n_cited_valid += 1
        if cited:
            gs.n_items_any_cite += 1
        # gather entities/predicates from the item's graph_query SPARQL
        entities: set[str] = set()
        had_query = False
        for step in tr.steps:
            if step.tool == "graph_query":
                sparql = str(step.args.get("sparql", ""))
                if sparql:
                    had_query = True
                    ents, preds = parse_sparql(sparql)
                    entities |= ents
                    gs.predicate_use.update(preds)
        if cited and had_query:
            gs.n_faithful_eligible += 1
            overlap = len(cited_canon & entities) / len(cited_canon) if cited_canon else 0.0
            gs.faithfulness.append(overlap)
            if overlap >= 0.999:
                gs.n_items_all_faithful += 1
    return gs


def make_figure(gs: GroundingStats, out: Path, title: str = "") -> None:
    plt = get_plt()
    colors = mpf.plasma_at([0.15, 0.5, 0.82])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.suptitle(title, fontsize=21, y=1.02)

    # (1) cited-IRI count distribution
    ax = axes[0]
    if gs.cited_counts:
        hi = max(gs.cited_counts)
        ax.hist(gs.cited_counts, bins=range(0, hi + 2), color=colors[0], align="left", rwidth=0.85)
    ax.set_xlabel("cited IRIs per item", fontsize=16)
    ax.set_ylabel("items", fontsize=16)
    ax.set_title("Grounding-citation count", fontsize=18)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=mpf.GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # (2) predicate usage
    ax = axes[1]
    top = gs.predicate_use.most_common(8)
    labels = [PREDICATE_LABELS.get(k, k) for k, _ in top]
    vals = [v for _, v in top]
    ax.barh(range(len(labels)), vals, color=colors[1])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=14)
    ax.invert_yaxis()
    ax.set_xlabel("occurrences in SPARQL", fontsize=16)
    ax.set_title("Predicate usage", fontsize=18)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=mpf.GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # (3) faithfulness distribution
    ax = axes[2]
    if gs.faithfulness:
        ax.hist(gs.faithfulness, bins=[i / 10 for i in range(0, 11)], color=colors[2], rwidth=0.9)
        mean_f = statistics.fmean(gs.faithfulness)
        ax.axvline(mean_f, color=mpf.INK, lw=1.2, ls="--")
        ax.set_title(f"Citation faithfulness (mean={mean_f:.2f})", fontsize=18)
    else:
        ax.text(
            0.5,
            0.5,
            "no eligible items\n(needs cites + a graph_query)",
            ha="center",
            va="center",
            fontsize=14,
            transform=ax.transAxes,
        )
        ax.set_title("Citation faithfulness", fontsize=18)
    ax.set_xlabel("fraction of cited IRIs seen in own SPARQL", fontsize=15)
    ax.set_ylabel("items", fontsize=16)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=mpf.GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.tight_layout()
    save(fig, out)


def write_csv(gs: GroundingStats, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cc = gs.cited_counts
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["n_traces", gs.n_traces])
        w.writerow(["items_with_any_citation", gs.n_items_any_cite])
        w.writerow(["cited_iris_total", gs.n_cited_total])
        w.writerow(["cited_iris_valid", gs.n_cited_valid])
        w.writerow(["cited_valid_frac", f"{(gs.n_cited_valid / gs.n_cited_total if gs.n_cited_total else 0):.4f}"])
        w.writerow(["cited_per_item_mean", f"{(statistics.fmean(cc) if cc else 0):.3f}"])
        w.writerow(["cited_per_item_median", statistics.median(cc) if cc else 0])
        w.writerow(["faithfulness_eligible_items", gs.n_faithful_eligible])
        w.writerow(["faithfulness_mean", f"{(statistics.fmean(gs.faithfulness) if gs.faithfulness else 0):.4f}"])
        w.writerow(["items_fully_faithful", gs.n_items_all_faithful])
        w.writerow([])
        w.writerow(["namespace", "cited_iri_count"])
        for k, v in gs.ns_breakdown.most_common():
            w.writerow([k, v])
        w.writerow([])
        w.writerow(["predicate", "label", "occurrences"])
        for k, v in gs.predicate_use.most_common():
            w.writerow([k, PREDICATE_LABELS.get(k, ""), v])
