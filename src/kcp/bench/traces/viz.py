"""Shared plotting helpers: the house style plus a Graphviz DOT renderer.

Keeps the trace-analysis figures visually consistent with the rest of the project
(plasma palette, DPI 200, white background, despined axes) and provides a dependency-free
Markov-graph renderer that emits Graphviz DOT text and shells out to the ``dot`` binary
(the ``graphviz`` Python package is not installed in this env).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from kcp.bench.config import MODEL_ORDER
from kcp.bench.figures import style as mpf

INK = mpf.INK
MUTED = mpf.MUTED
GRID = mpf.GRID

_DOT = shutil.which("dot")


def get_plt():
    return mpf.plt


def style_axis(ax, ymax: float = 1.0):
    mpf.style_axis(ax, ymax=ymax)


def save(fig, out: Path):
    """Save with the house params (DPI 200, white bg, tight bbox)."""
    plt = get_plt()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def model_colors() -> dict[str, tuple]:
    """A stable plasma color per model (color follows the entity, not its rank)."""
    positions = [i / (len(MODEL_ORDER) - 1) for i in range(len(MODEL_ORDER))]
    return dict(zip(MODEL_ORDER, mpf.plasma_at(positions), strict=False))


def hex_from_rgba(rgba) -> str:
    r, g, b = (int(round(float(c) * 255)) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


# --- Graphviz DOT -----------------------------------------------------------


def render_dot(dot_text: str, out_stem: Path, formats: tuple[str, ...] = ("png", "svg")) -> list[Path]:
    """Render DOT text to the given formats via the ``dot`` binary.

    Always writes the ``.dot`` source next to the outputs so a figure can be
    regenerated/tweaked by hand. Returns the list of files written. If ``dot`` is
    unavailable only the ``.dot`` source is written (callers should also provide a
    matplotlib fallback such as :func:`transition_matrix_heatmap`).
    """
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    dot_path = out_stem.with_suffix(".dot")
    dot_path.write_text(dot_text, encoding="utf-8")
    written = [dot_path]
    if not _DOT:
        return written
    for fmt in formats:
        target = out_stem.with_suffix(f".{fmt}")
        # Raster at higher DPI so the (publication-sized) fonts stay crisp.
        extra = ["-Gdpi=200"] if fmt == "png" else []
        try:
            subprocess.run(
                [_DOT, f"-T{fmt}", *extra, str(dot_path), "-o", str(target)],
                check=True,
                capture_output=True,
            )
            written.append(target)
        except subprocess.CalledProcessError as exc:  # pragma: no cover - env issue
            sys.stderr.write(f"[viz] dot failed for {target}: {exc.stderr.decode()[:300]}\n")
    return written


def dot_escape(label: str) -> str:
    """Escape a DOT label. Only quotes are escaped so intentional ``\\n`` line breaks
    in labels survive (none of our labels contain literal backslashes)."""
    return label.replace('"', '\\"')
