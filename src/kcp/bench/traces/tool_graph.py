"""Tool-call state-transition (Markov) graph.

From START, how often does the agent move to each tool, loop, and reach END? Aggregates
transition counts over all items in a run (or a pooled set), then renders:
  * a Graphviz DOT diagram (nodes colored by per-tool error rate, edge width ~ P(next|cur)),
  * a transition-probability matrix heatmap (matplotlib; no-Graphviz fallback / companion),
  * edges.csv and nodes.csv for reproducibility.

Applies to the agentic ``cartridge`` arm; non-agentic arms have empty traces.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from kcp.bench.traces.load import END, INVALID_STATE, START, STATE_ORDER, Trace
from kcp.bench.traces.viz import dot_escape, get_plt, render_dot, save


@dataclass
class ToolGraph:
    node_visits: Counter = field(default_factory=Counter)  # state -> times entered
    node_steps: Counter = field(default_factory=Counter)  # state -> real tool-step count
    node_errors: Counter = field(default_factory=Counter)  # state -> errored steps
    edges: Counter = field(default_factory=Counter)  # (src, dst) -> count
    invalid_names: Counter = field(default_factory=Counter)  # raw name -> count
    n_traces: int = 0
    n_agentic: int = 0  # traces with >= 1 step
    title: str = ""

    def out_total(self, src: str) -> int:
        return sum(c for (s, _d), c in self.edges.items() if s == src)

    def prob(self, src: str, dst: str) -> float:
        tot = self.out_total(src)
        return self.edges[(src, dst)] / tot if tot else 0.0

    def error_rate(self, state: str) -> float:
        steps = self.node_steps[state]
        return self.node_errors[state] / steps if steps else 0.0

    def present_states(self) -> list[str]:
        seen = set(self.node_visits) | {s for (s, _d) in self.edges} | {d for (_s, d) in self.edges}
        ordered = [s for s in STATE_ORDER if s in seen]
        extra = sorted(s for s in seen if s not in STATE_ORDER)
        return ordered + extra


def aggregate_graph(traces: Iterable[Trace], title: str = "") -> ToolGraph:
    g = ToolGraph(title=title)
    for tr in traces:
        g.n_traces += 1
        if tr.steps:
            g.n_agentic += 1
        seq = tr.state_sequence(terminals=True)
        for state in seq:
            g.node_visits[state] += 1
        for a, b in zip(seq, seq[1:], strict=False):
            g.edges[(a, b)] += 1
        for step in tr.steps:
            g.node_steps[step.state] += 1
            if not step.ok:
                g.node_errors[step.state] += 1
            if step.state == INVALID_STATE:
                g.invalid_names[step.tool] += 1
    return g


# --- DOT rendering ----------------------------------------------------------


def _err_fill(rate: float) -> str:
    """Light -> warm fill encoding a node's error rate (0 -> pale, 1 -> strong orange)."""
    # interpolate between #f4f4f2 (pale) and #d1495b (alarm)
    lo = (0xF4, 0xF4, 0xF2)
    hi = (0xD1, 0x49, 0x5B)
    r = tuple(int(round(lo[i] + (hi[i] - lo[i]) * rate)) for i in range(3))
    return f"#{r[0]:02x}{r[1]:02x}{r[2]:02x}"


def graph_to_dot(
    g: ToolGraph,
    title: str | None = None,
    min_prob: float = 0.0,
    top_k: int | None = None,
    rankdir: str = "LR",
    ratio: str | None = None,
) -> str:
    """Render the transition graph as DOT.

    ``min_prob``/``top_k`` prune edges for legibility on dense pooled graphs: an edge
    survives if it starts at START, its P(dst|src) >= ``min_prob``, or it is among the
    ``top_k`` most frequent out-edges of its source. Defaults keep every edge (used for
    the clean single-file figures). ``rankdir`` ("LR"/"TB") and ``ratio`` (e.g.
    "compress" or a float) control layout aspect for a squarer publication shape."""
    title = title if title is not None else g.title
    keep: set[tuple[str, str]] | None = None
    restored: set[tuple[str, str]] = set()
    if min_prob > 0.0 or top_k is not None:
        keep = set()
        srcs = {s for (s, _d) in g.edges}
        for src in srcs:
            outs = sorted(((d, c) for (s, d), c in g.edges.items() if s == src), key=lambda kv: -kv[1])
            for i, (d, _c) in enumerate(outs):
                if src == START or g.prob(src, d) >= min_prob or (top_k is not None and i < top_k):
                    keep.add((src, d))

        # Reachability repair: pruning can orphan a rarely-used node from START
        # (e.g. get_summary, which is seldom called and almost never first).
        # For any present node left unreachable, add back its strongest incoming
        # edge (preferring a source already reachable) so the connection — and
        # its count — is still shown. These restored edges are drawn dotted.
        def _reachable() -> set[str]:
            seen = {START}
            frontier = [START]
            while frontier:
                cur = frontier.pop()
                for s, d in keep:
                    if s == cur and d not in seen:
                        seen.add(d)
                        frontier.append(d)
            return seen

        present = [s for s in g.present_states() if s not in (START, END)]
        changed = True
        while changed:
            changed = False
            reach = _reachable()
            for state in present:
                if state in reach:
                    continue
                ins = [((s, d), c) for (s, d), c in g.edges.items() if d == state and s != state]
                if not ins:
                    continue
                reachable_ins = [e for e in ins if e[0][0] in reach]
                best = max(reachable_ins or ins, key=lambda kv: kv[1])[0]
                keep.add(best)
                restored.add(best)
                changed = True
    lines = [
        "digraph tool_transitions {",
        f"  rankdir={rankdir};",
        "  bgcolor=white;",
        (f"  ratio={ratio};" if ratio else "  // default aspect"),
        # tight spacing keeps the graph compact so node text stays large after fit
        "  ranksep=0.45; nodesep=0.28;",
        f'  graph [fontname="Helvetica", fontsize=40, labelloc=t, label="{dot_escape(title)}"];',
        '  node  [fontname="Helvetica", fontsize=44, style="filled,rounded", '
        'shape=box, color="#52514e", penwidth=1.6];',
        '  edge  [fontname="Helvetica", fontsize=30, color="#7a7a77"];',
    ]
    # terminal nodes
    lines.append(
        f'  "{START}" [shape=circle, style=filled, fillcolor="#0b0b0b", fontcolor=white, width=0.5, label="START"];'
    )
    lines.append(
        f'  "{END}" [shape=doublecircle, style=filled, fillcolor="#e3e3df", fontcolor="#0b0b0b", label="END"];'
    )
    for state in g.present_states():
        if state in (START, END):
            continue
        rate = g.error_rate(state)
        parts = [state]
        if g.node_steps.get(state):
            parts.append(f"err={rate * 100:.0f}%")
        label = "\\n".join(parts)
        extra = ""
        if state == INVALID_STATE:
            extra = ', style="filled,rounded,dashed", color="#d1495b"'
        lines.append(f'  "{state}" [label="{dot_escape(label)}", fillcolor="{_err_fill(rate)}"{extra}];')
    # edges
    for (src, dst), count in sorted(g.edges.items(), key=lambda kv: -kv[1]):
        if keep is not None and (src, dst) not in keep:
            continue
        p = g.prob(src, dst)
        pen = 0.6 + 5.0 * p
        # de-emphasize self loops slightly for readability
        style = ' style="dashed"' if src == dst else ""
        # restored below-threshold edge (kept only to reconnect an orphaned node):
        # draw bold + coloured + larger label so it reads clearly in print.
        if (src, dst) in restored:
            lines.append(
                f'  "{src}" -> "{dst}" [penwidth=2.4, style="dotted", '
                f'color="#2166ac", fontcolor="#2166ac", fontsize=30, '
                f'label="{p * 100:.0f}%  ({count})"];'
            )
            continue
        lines.append(f'  "{src}" -> "{dst}" [penwidth={pen:.2f}, label="{p * 100:.0f}%  ({count})"{style}];')
    lines.append("}")
    return "\n".join(lines)


# --- matrix heatmap ---------------------------------------------------------


def transition_matrix_heatmap(g: ToolGraph, out: Path, title: str = "") -> None:
    plt = get_plt()
    states = g.present_states()
    srcs = [s for s in states if s != END]
    dsts = [s for s in states if s != START]
    mat = [[g.prob(s, d) for d in dsts] for s in srcs]

    fig, ax = plt.subplots(figsize=(0.9 * len(dsts) + 2.2, 0.7 * len(srcs) + 1.8))
    im = ax.imshow(mat, cmap="plasma", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(dsts)))
    ax.set_yticks(range(len(srcs)))
    ax.set_xticklabels(dsts, rotation=40, ha="right", fontsize=14)
    ax.set_yticklabels(srcs, fontsize=14)
    ax.set_xlabel("next state", fontsize=16)
    ax.set_ylabel("current state", fontsize=16)
    if title:
        ax.set_title(title, fontsize=19)
    for i, _s in enumerate(srcs):
        for j, _d in enumerate(dsts):
            v = mat[i][j]
            if v > 0:
                ax.text(
                    j,
                    i,
                    f"{v * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="white" if v < 0.55 else "#0b0b0b",
                )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(next | current)", fontsize=14)
    cbar.ax.tick_params(labelsize=13)
    save(fig, out)


# --- CSV outputs ------------------------------------------------------------


def write_edges_csv(g: ToolGraph, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["src", "dst", "count", "prob_given_src"])
        for (src, dst), count in sorted(g.edges.items(), key=lambda kv: (kv[0][0], -kv[1])):
            w.writerow([src, dst, count, f"{g.prob(src, dst):.4f}"])


def write_nodes_csv(g: ToolGraph, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["state", "visits", "steps", "errors", "error_rate"])
        for state in g.present_states():
            w.writerow(
                [
                    state,
                    g.node_visits.get(state, 0),
                    g.node_steps.get(state, 0),
                    g.node_errors.get(state, 0),
                    f"{g.error_rate(state):.4f}",
                ]
            )
        if g.invalid_names:
            for name, c in g.invalid_names.most_common():
                w.writerow([f"invalid:{name}", c, c, c, "1.0000"])


def render_all(g: ToolGraph, out_dir: Path, stem: str, title: str) -> None:
    render_dot(graph_to_dot(g, title), out_dir / f"{stem}_tool_transition")
    transition_matrix_heatmap(g, out_dir / f"{stem}_transition_matrix.png", title)
    write_edges_csv(g, out_dir / f"{stem}_transitions_edges.csv")
    write_nodes_csv(g, out_dir / f"{stem}_transitions_nodes.csv")
