#!/usr/bin/env python3
"""Shared figure style for the QEM absorption paper.

One place decides typography, palette, sizing and chrome, so every figure in
the paper reads as one system. Figures are emitted as vector PDF (what LaTeX
embeds) plus a 400-dpi PNG for slides and quick review.

Sizing. Widths are expressed as fractions of the text column and converted
here, so retargeting a two-column venue is a single edit to COLWIDTH_IN.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# arXiv preprint: article, 1in margins on US letter -> 6.5in of text.
# A two-column venue would set this to 3.4 (column) / 7.0 (full width).
COLWIDTH_IN = 6.5

# --- palette ---------------------------------------------------------------
# Regime colours are carried over from the campaign's own figures: a
# green/purple/magenta triple that stays distinguishable under deuteranopia and
# in greyscale (luminance 0.42 / 0.31 / 0.48).
REGIME_COLOR = {
    "clean_trained": "#1b7837",
    "head_refit": "#762a83",
    "noise_aware_trained": "#c51b7d",
}
# Sequential ramp for ordering methods by variance amplification: light = cheap.
METHOD_RAMP = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#084594"]
# Two-part decompositions (bias vs variance) use the ends of one ramp rather
# than a red/blue pair, so the figure survives greyscale printing.
BIAS_COLOR, VAR_COLOR = "#2c7fb8", "#f0a202"
NEUTRAL = "#444444"
GRID = "#cccccc"
ZERO = "#222222"

RC = {
    # Type 42 embeds TrueType outlines: text stays selectable and searchable
    # in the PDF, which arXiv's checker and most venues require.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    # Computer Modern, to match the document body (lmodern in venue.tex).
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 10,
    "axes.titleweight": "normal",
    "figure.titleweight": "normal",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#111111",
    "text.color": "#111111",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.7,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.6,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.4,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0,
    "errorbar.capsize": 2,
    "figure.dpi": 140,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    # Renders tick labels in mathtext so the minus sign is a real minus, not a
    # hyphen -- the single most common giveaway of an unstyled matplotlib figure.
    "axes.formatter.use_mathtext": True,
}


def use() -> None:
    plt.rcParams.update(RC)


def figure(width_frac: float = 1.0, height_in: float = 2.6, **kw):
    """A figure sized as a fraction of the text column."""
    return plt.subplots(figsize=(COLWIDTH_IN * width_frac, height_in), **kw)


def panel_letters(axes, letters=None, dx: float = -0.06, dy: float = 1.06) -> None:
    """Label multi-panel figures (a), (b), ... outside the axes, upper left."""
    letters = letters or [f"({c})" for c in "abcdefgh"]
    for ax, lab in zip(np.ravel(axes) if hasattr(axes, "__len__") else [axes], letters):
        ax.text(dx, dy, lab, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9.5, fontweight="bold")


def zero_line(ax, horizontal: bool = True) -> None:
    """The gain=0 reference. Drawn as a rule, distinct from the gridlines."""
    fn = ax.axhline if horizontal else ax.axvline
    fn(0, color=ZERO, lw=0.9, ls=(0, (4, 2)), zorder=1.5)


def save(fig, outdir, name: str) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf")
    fig.savefig(outdir / f"{name}.png")
    plt.close(fig)
    print(f"  ok  {name}")


import numpy as np  # noqa: E402  (used by panel_letters)
