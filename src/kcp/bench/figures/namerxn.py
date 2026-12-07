"""One slice of the NameRxn-style reaction taxonomy in rxclass-core.

Four classes along a single subclass chain, each with exactly the literals the
cartridge asserts on it (code, functional groups, mechanism, SMIRKS); nothing is
inherited onto the drawing. ``tests/test_bench.py`` checks these facts against
the cartridge ABox.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from kcp.bench.figures.style import INK, MUTED, plasma_at, plt

# Chain used in the methods write-up: 1.3 ⊒ 1.3.11 ⊒ 1.3.11.1 ⊒ 1.3.11.1.1.
CLASSES = [
    {
        "code": "1.3",
        "label": "N-arylation with Ar-X",
        "functional_groups": [],
        "mechanisms": [],
        "smirks": [],
    },
    {
        "code": "1.3.11",
        "label": "N-arylation with Arylboronic Acids",
        "functional_groups": [],
        "mechanisms": [],
        "smirks": [],
    },
    {
        "code": "1.3.11.1",
        "label": "Arylboronic Acid + N-Heterocycle",
        "functional_groups": ["Arylboronic Acid", "N-Heterocycle"],
        "mechanisms": [],
        "smirks": [
            "[c;H0;D3;+0:1]:[n;H1;D2;+0:2]:[c;H0;D3;+0:3].[c;H0;D3;+0:4](-[B;H0;D3;+0](-[O;H1;D1;+0])-[O;H1;D1;+0])(:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]>>[c;H0;D3;+0:1]:[n;H0;D3;+0:2](-[c;H0;D3;+0:4](:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]):[c;H0;D3;+0:3]",
            "[c;H0;D3;+0:1]:[n;H1;D2;+0:2]:[c;H0;D3;+0:3].[c;H0;D3;+0:4](-[B;H0;D3;+0](-[O;H1;D1;+0])-[O;H1;D1;+0])(:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]>>[c;H0;D3;+0:1]:[n;H0;D3;+0:2](:[c;H0;D3;+0:3])-[c;H0;D3;+0:4](:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]",
            "[c;H0;D3;+0:1]:[n;H1;D2;+0:2]:[c;H1;D2;+0:3].[c;H0;D3;+0:4](-[B;H0;D3;+0](-[O;H1;D1;+0])-[O;H1;D1;+0])(:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]>>[c;H0;D3;+0:1]:[n;H0;D3;+0:2](:[c;H1;D2;+0:3])-[c;H0;D3;+0:4](:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]",
        ],
    },
    {
        "code": "1.3.11.1.1",
        "label": "cond: Chan-Lam Coupling",
        "functional_groups": [],
        "mechanisms": ["Chan-Lam Coupling"],
        "smirks": [
            "[c;H0;D3;+0:1]:[n;H1;D2;+0:2]:[c;H0;D3;+0:3].[c;H0;D3;+0:4](-[B;H0;D3;+0](-[O;H1;D1;+0])-[O;H1;D1;+0])(:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]>>[c;H0;D3;+0:1]:[n;H0;D3;+0:2](-[c;H0;D3;+0:4](:[c;H1;D2;+0:5]):[c;H1;D2;+0:6]):[c;H0;D3;+0:3]",
        ],
    },
]

# Axes are in inches, so a font of N pt needs about N/72 inches of line height.
PROP_LH = 0.32
SMI_LH = 0.20
WRAP = 108


def _blocks(cls: dict) -> list[dict]:
    """Visual blocks inside one class card, top to bottom."""
    blocks: list[dict] = [
        {"kind": "title", "h": 0.46},
        {"kind": "prop", "key": "code", "val": cls["code"], "h": PROP_LH},
    ]
    for group in cls["functional_groups"]:
        blocks.append({"kind": "prop", "key": "functional group", "val": group, "h": PROP_LH})
    for mech in cls["mechanisms"]:
        blocks.append({"kind": "prop", "key": "mechanism", "val": mech, "h": PROP_LH})
    for i, smi in enumerate(cls["smirks"], start=1):
        wrapped = textwrap.wrap(smi, WRAP) or [""]
        blocks.append(
            {
                "kind": "smirks",
                "key": f"SMIRKS {i}",
                "lines": wrapped,
                "h": 0.16 + SMI_LH * len(wrapped),
            }
        )
    return blocks


def render(out_dir: Path) -> None:

    colors = plasma_at([0.18, 0.40, 0.62, 0.82])
    prepared = [(cls, _blocks(cls)) for cls in CLASSES]
    pad_y = 0.22
    gap = 0.70
    card_h = [pad_y * 2 + sum(b["h"] for b in blocks) for _, blocks in prepared]
    header = 1.05
    width_in = 13.4
    height_in = header + sum(card_h) + gap * (len(prepared) - 1) + 0.25
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, width_in)
    ax.set_ylim(0, height_in)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.25, height_in - 0.12, "NameRxn classes, one chain", fontsize=20, color=INK, va="top", ha="left")
    ax.text(
        0.25,
        height_in - 0.52,
        "Four classes from rxclass-core. The arrow is rdfs:subClassOf, "
        "child pointing at its parent. Facts are only those stored on that class.",
        fontsize=11,
        color=MUTED,
        va="top",
        ha="left",
    )

    left, width = 0.25, width_in - 0.5
    y = height_in - header
    boxes: list[tuple[float, float]] = []
    for (cls, blocks), height, color in zip(prepared, card_h, colors, strict=False):
        bottom = y - height
        ax.add_patch(
            FancyBboxPatch(
                (left, bottom),
                width,
                height,
                boxstyle="round,pad=0.012,rounding_size=0.08",
                facecolor="#fbfbfb",
                edgecolor=color,
                linewidth=2.0,
            )
        )
        cursor = y - pad_y
        for block in blocks:
            if block["kind"] == "title":
                ax.text(
                    left + 0.28, cursor, cls["code"], fontsize=16, color=color, fontweight="bold", va="top", ha="left"
                )
                ax.text(left + 2.15, cursor, cls["label"], fontsize=16, color=INK, va="top", ha="left")
            elif block["kind"] == "prop":
                ax.text(left + 0.28, cursor, block["key"], fontsize=12, color=MUTED, va="top", ha="left")
                ax.text(left + 2.15, cursor, block["val"], fontsize=12, color=INK, va="top", ha="left")
            else:
                ax.text(left + 0.28, cursor, block["key"], fontsize=11, color=MUTED, va="top", ha="left")
                line_y = cursor
                for line in block["lines"]:
                    ax.text(
                        left + 2.15,
                        line_y,
                        line,
                        fontsize=8.5,
                        color=INK,
                        va="top",
                        ha="left",
                        fontfamily="DejaVu Sans Mono",
                    )
                    line_y -= SMI_LH
            cursor -= block["h"]
        boxes.append((y, bottom))
        y = bottom - gap

    cx = left + 0.55
    for (_, bot_a), (top_b, _) in zip(boxes, boxes[1:], strict=False):
        ax.add_patch(
            FancyArrowPatch(
                (cx, top_b),
                (cx, bot_a),
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.3,
                color=MUTED,
                shrinkA=2,
                shrinkB=2,
            )
        )
        ax.text(cx + 0.16, (bot_a + top_b) / 2, "subClassOf", fontsize=10, color=MUTED, va="center", ha="left")

    out = out_dir / "fig_namerxn_four_classes.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
