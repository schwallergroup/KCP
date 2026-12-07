"""Rule-based reasoning-move analysis of the chain-of-thought (``reasoning_content``).

Segments each trace's CoT into sentences, tags every segment with a reasoning *move*
from a keyword lexicon, and builds a move-transition graph (analogous to the tool graph):
from the start of thinking, how often does the model move between PLAN, SEARCH,
HYPOTHESIZE, VERIFY, self-correct (BACKTRACK), reference grounding (GROUND), and CONCLUDE?

Deterministic and API-free. Gated on availability: non-reasoning models (mistral, apertus)
carry no reasoning_content, so coverage is reported.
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
from kcp.bench.traces.viz import dot_escape, get_plt, hex_from_rgba, render_dot, save

START = "⟨start⟩"
END = "⟨end⟩"

# Move vocabulary in priority order (first match wins). BACKTRACK first so self-
# correction is never masked by a co-occurring weaker cue.
MOVES = ("BACKTRACK", "VERIFY", "CONCLUDE", "SEARCH", "GROUND", "PLAN", "HYPOTHESIZE", "OTHER")

# Lexicons (lowercased substring / regex cues).
_LEX = {
    "BACKTRACK": [
        r"\bwait\b",
        r"\bactually\b",
        r"\bhold on\b",
        r"reconsider",
        r"that'?s odd",
        r"doesn'?t make sense",
        r"\bhmm+\b",
        r"on second thought",
        r"\bbut wait\b",
        r"i was wrong",
        r"\bcorrection\b",
        r"let me re-?",
        r"\bno,\s",
        r"scratch that",
        r"that'?s not right",
        r"\boops\b",
        r"rethink",
    ],
    "VERIFY": [
        r"double.?check",
        r"\bverify\b",
        r"\bconfirm\b",
        r"make sure",
        r"\bensure\b",
        r"sanity",
        r"let me check",
        r"cross.?check",
        r"to be sure",
    ],
    "CONCLUDE": [
        r"the answer is",
        r"final answer",
        r"\bconclusion\b",
        r"\bthus\b",
        r"the conjugate (base|acid) (of .+ )?is",
        r"so the answer",
        r"in summary",
        r"therefore,? the",
        r"my answer",
    ],
    "SEARCH": [
        r"\bsearch\b",
        r"look up",
        r"look for",
        r"\bfind\b",
        r"\bquery\b",
        r"retrieve",
        r"let me look",
        r"i'?ll search",
    ],
    "GROUND": [
        r"chebi_?\d+",
        r"\bro_?\d+",
        r"\bsparql\b",
        r"semantic_search",
        r"graph_query",
        r"get_manifest",
        r"structure_op",
        r"\biri\b",
        r"\bsmiles\b",
        r"synonym",
        r"the manifest",
        r"the property",
    ],
    "PLAN": [
        r"let me\b",
        r"i need to",
        r"\bfirst\b",
        r"\bnext\b",
        r"i should",
        r"\bplan\b",
        r"\bstep\b",
        r"then i",
        r"\blet'?s\b",
        r"i'?ll\b",
        r"i will\b",
        r"my approach",
    ],
    "HYPOTHESIZE": [
        r"\bmaybe\b",
        r"\bperhaps\b",
        r"could be",
        r"i think",
        r"\bprobably\b",
        r"this means",
        r"\btherefore\b",
        r"suggests",
        r"\blikely\b",
        r"that would",
        r"which means",
        r"so the",
        r"implies",
    ],
}
_LEX_COMPILED = {m: [re.compile(p) for p in pats] for m, pats in _LEX.items()}

_SEG_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def segment(text: str) -> list[str]:
    return [s.strip() for s in _SEG_SPLIT.split(text) if s.strip()]


def tag_segment(seg: str) -> str:
    low = seg.lower()
    for move in MOVES[:-1]:  # OTHER is the fallback
        for pat in _LEX_COMPILED[move]:
            if pat.search(low):
                return move
    return "OTHER"


def tag_trace(text: str) -> list[str]:
    return [tag_segment(s) for s in segment(text)]


@dataclass
class ReasoningResult:
    n_traces: int = 0
    n_with_reasoning: int = 0
    move_counts: Counter = field(default_factory=Counter)
    node_visits: Counter = field(default_factory=Counter)
    edges: Counter = field(default_factory=Counter)
    backtracks: list[int] = field(default_factory=list)
    words: list[int] = field(default_factory=list)
    n_segments: list[int] = field(default_factory=list)
    per_item: list[dict] = field(default_factory=list)

    def prob(self, src: str, dst: str) -> float:
        tot = sum(c for (s, _d), c in self.edges.items() if s == src)
        return self.edges[(src, dst)] / tot if tot else 0.0

    @property
    def coverage(self) -> float:
        return self.n_with_reasoning / self.n_traces if self.n_traces else 0.0


def compute(traces: Sequence[Trace]) -> ReasoningResult:
    rr = ReasoningResult()
    for tr in traces:
        rr.n_traces += 1
        text = tr.reasoning_content
        if not text.strip():
            continue
        rr.n_with_reasoning += 1
        moves = tag_trace(text)
        nbt = sum(1 for m in moves if m == "BACKTRACK")
        nwords = len(text.split())
        rr.backtracks.append(nbt)
        rr.words.append(nwords)
        rr.n_segments.append(len(moves))
        for m in moves:
            rr.move_counts[m] += 1
        seq = [START, *moves, END]
        for s in seq:
            rr.node_visits[s] += 1
        for a, b in zip(seq, seq[1:], strict=False):
            rr.edges[(a, b)] += 1
        rr.per_item.append(
            {
                "item_id": tr.item_id,
                "arm": tr.arm,
                "model": tr.model,
                "run_index": tr.run_index,
                "n_segments": len(moves),
                "n_backtrack": nbt,
                "has_backtrack": int(nbt > 0),
                "n_words": nwords,
            }
        )
    return rr


# --- move-transition graph (DOT) -------------------------------------------


def graph_to_dot(rr: ReasoningResult, title: str = "", min_prob: float = 0.15, top_k: int = 3) -> str:
    """Emit the move-transition graph. To stay legible (moves are near-fully-
    connected), keep only edges with P >= ``min_prob`` OR among the top ``top_k``
    outgoing edges of their source; START edges are always kept."""
    keep: set[tuple[str, str]] = set()
    srcs = {s for (s, _d) in rr.edges}
    for src in srcs:
        outs = sorted(((d, c) for (s, d), c in rr.edges.items() if s == src), key=lambda kv: -kv[1])
        for i, (d, _c) in enumerate(outs):
            if src == START or i < top_k or rr.prob(src, d) >= min_prob:
                keep.add((src, d))
    move_colors = dict(zip(MOVES, mpf.plasma_at([i / (len(MOVES) - 1) for i in range(len(MOVES))]), strict=False))
    lines = [
        "digraph reasoning_moves {",
        "  rankdir=LR;",
        "  bgcolor=white;",
        f'  graph [fontname="Helvetica", fontsize=21, labelloc=t, label="{dot_escape(title)}"];',
        '  node  [fontname="Helvetica", fontsize=18, style="filled,rounded", shape=box];',
        '  edge  [fontname="Helvetica", fontsize=14, color="#7a7a77"];',
        f'  "{START}" [shape=circle, style=filled, fillcolor="#0b0b0b", fontcolor=white, width=0.4];',
        f'  "{END}" [shape=doublecircle, style=filled, fillcolor="#e3e3df"];',
    ]
    for move in MOVES:
        if rr.move_counts.get(move):
            fill = hex_from_rgba(move_colors[move])
            n = rr.move_counts[move]
            # dark fills need light text
            r, g, b = int(fill[1:3], 16), int(fill[3:5], 16), int(fill[5:7], 16)
            fc = "white" if (0.299 * r + 0.587 * g + 0.114 * b) < 140 else "#0b0b0b"
            lines.append(f'  "{move}" [label="{move}\\nn={n}", fillcolor="{fill}", fontcolor="{fc}"];')
    for (src, dst), _count in sorted(rr.edges.items(), key=lambda kv: -kv[1]):
        if (src, dst) not in keep:
            continue
        p = rr.prob(src, dst)
        pen = 0.6 + 4.5 * p
        style = ' style="dashed"' if src == dst else ""
        lines.append(f'  "{src}" -> "{dst}" [penwidth={pen:.2f}, label="{p * 100:.0f}%"{style}];')
    lines.append("}")
    return "\n".join(lines)


def make_figure(rr: ReasoningResult, out: Path, title: str = "") -> None:
    plt = get_plt()
    colors = mpf.plasma_at([0.15, 0.5, 0.82])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.suptitle(f"{title}   (reasoning coverage {rr.coverage * 100:.0f}%)", fontsize=21, y=1.02)

    # (1) move frequency
    ax = axes[0]
    present = [m for m in MOVES if rr.move_counts.get(m)]
    vals = [rr.move_counts[m] for m in present]
    ax.bar(range(len(present)), vals, color=colors[0])
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(present, rotation=40, ha="right", fontsize=14)
    ax.set_ylabel("segments", fontsize=16)
    ax.set_title("Reasoning-move frequency", fontsize=18)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=mpf.GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # (2) backtracks per item
    ax = axes[1]
    if rr.backtracks:
        hi = max(rr.backtracks)
        ax.hist(rr.backtracks, bins=range(0, hi + 2), color=colors[1], align="left", rwidth=0.85)
        mean_bt = statistics.fmean(rr.backtracks)
        ax.set_title(f"Self-corrections / item (mean={mean_bt:.2f})", fontsize=18)
    else:
        ax.set_title("Self-corrections / item", fontsize=18)
    ax.set_xlabel("BACKTRACK segments", fontsize=16)
    ax.set_ylabel("items", fontsize=16)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=mpf.GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # (3) reasoning length
    ax = axes[2]
    if rr.words:
        ax.hist(rr.words, bins=20, color=colors[2])
        med = statistics.median(rr.words)
        ax.axvline(med, color=mpf.INK, lw=1.2, ls="--")
        ax.set_title(f"Reasoning length (median={med:g} words)", fontsize=18)
    else:
        ax.set_title("Reasoning length", fontsize=18)
    ax.set_xlabel("words in reasoning_content", fontsize=16)
    ax.set_ylabel("items", fontsize=16)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=mpf.GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    fig.tight_layout()
    save(fig, out)


def write_csv(rr: ReasoningResult, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        w.writerow(["n_traces", rr.n_traces])
        w.writerow(["n_with_reasoning", rr.n_with_reasoning])
        w.writerow(["coverage", f"{rr.coverage:.4f}"])
        w.writerow(["mean_segments", f"{(statistics.fmean(rr.n_segments) if rr.n_segments else 0):.3f}"])
        w.writerow(["mean_backtracks", f"{(statistics.fmean(rr.backtracks) if rr.backtracks else 0):.4f}"])
        w.writerow(
            [
                "frac_items_with_backtrack",
                f"{(sum(1 for b in rr.backtracks if b) / len(rr.backtracks) if rr.backtracks else 0):.4f}",
            ]
        )
        w.writerow(["median_words", statistics.median(rr.words) if rr.words else 0])
        w.writerow([])
        w.writerow(["move", "segments"])
        for m in MOVES:
            if rr.move_counts.get(m):
                w.writerow([m, rr.move_counts[m]])
        w.writerow([])
        w.writerow(["src_move", "dst_move", "count", "prob_given_src"])
        for (src, dst), count in sorted(rr.edges.items(), key=lambda kv: (kv[0][0], -kv[1])):
            w.writerow([src, dst, count, f"{rr.prob(src, dst):.4f}"])


def render_all(rr: ReasoningResult, out_dir: Path, stem: str, title: str) -> None:
    if rr.n_with_reasoning == 0:
        return  # nothing to render for non-reasoning models
    render_dot(graph_to_dot(rr, title), out_dir / f"{stem}_reasoning_moves_graph")
    make_figure(rr, out_dir / f"{stem}_reasoning_moves.png", title)
    write_csv(rr, out_dir / f"{stem}_reasoning_moves.csv")
