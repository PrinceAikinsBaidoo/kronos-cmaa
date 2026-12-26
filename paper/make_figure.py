"""Draw the CMAA architecture figure (paper/figures/cmaa.pdf and .png).

Usage:
    python paper/make_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
FROZEN, TRAINED, FITTED, DATA = "#d9d9d9", "#cfe2f3", "#d9ead3", "#ffffff"
EDGE = "#333333"


def box(ax, x, y, w, h, text, color, fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec=EDGE, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=EDGE,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


def main() -> None:
    fig, ax = plt.subplots(figsize=(8.0, 3.7))
    ax.set_xlim(0, 16.4)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    fs = 6.6

    # price path
    bars = box(ax, 0.1, 5.5, 2.6, 1.2, "512 five-minute bars\nbefore origin($d$)", DATA, fs)
    kron = box(ax, 3.1, 5.5, 2.6, 1.2, "Kronos-small\n(frozen)", FROZEN, fs, bold=True)
    summ = box(ax, 6.1, 5.5, 2.9, 1.2, "final-layer states:\nlast bar, context mean\nPCA 64, linear", TRAINED, fs)
    # news path
    news = box(ax, 0.1, 3.2, 2.6, 1.5, "headlines available\nafter origin($d-1$)\nand by origin($d$)\n(at most 256)", DATA, fs)
    fin = box(ax, 3.1, 3.2, 2.6, 1.5, "FinBERT (frozen)\n[CLS] vector\n+ 3 probabilities", FROZEN, fs)
    tok = box(ax, 6.1, 3.2, 2.9, 1.5, "+ age at origin\n(+ gold: local flag)\nPCA 64, linear,\nLayerNorm", TRAINED, fs)
    null = box(ax, 6.1, 2.1, 2.9, 0.7, "learned null token", TRAINED, fs)
    # adapter
    att = box(ax, 9.9, 3.6, 2.2, 2.6, "cross-attention\n4 heads, width 32\n\n$q_j$ + Attn($q_j$, keys)\nfor $j$ = 1, 2", TRAINED, fs)
    mlp = box(ax, 12.5, 3.6, 2.2, 2.6, "MLP\n64 $\\to$ 32 $\\to$ 1\nlast layer\nstarts at 0\n\ncorrection $c(d)$", TRAINED, fs)
    # base
    rv = box(ax, 0.1, 0.4, 2.6, 1.1, "past daily RV,\nweekday of $d$", DATA, fs)
    har = box(ax, 3.1, 0.4, 5.9, 1.1, "HAR + weekday (OLS on log RV)", FITTED, fs + 0.4, bold=True)
    plus = box(ax, 13.15, 0.55, 0.9, 0.8, "+", "#ffffff", 12, bold=True)
    out = box(ax, 14.5, 0.3, 1.85, 1.3, "forecast\n$\\exp(\\mu + s^2/2)$", "#ffffff", fs)

    arrow(ax, right(bars), left(kron))
    arrow(ax, right(kron), left(summ))
    arrow(ax, right(news), left(fin))
    arrow(ax, right(fin), left(tok))
    arrow(ax, right(summ), (att[0], 6.1))
    ax.text(9.45, 6.35, "queries", fontsize=6, ha="center")
    arrow(ax, right(tok), (att[0], 4.0))
    arrow(ax, right(null), (att[0], 3.75), rad=0.25)
    ax.text(9.45, 4.15, "keys,\nvalues", fontsize=6, ha="center", va="bottom")
    arrow(ax, right(att), left(mlp))
    arrow(ax, right(rv), left(har))
    arrow(ax, bottom(mlp), top(plus))
    arrow(ax, right(har), left(plus))
    ax.text(11.0, 1.1, "base $\\mu_0(d)$", fontsize=6, ha="center")
    ax.text(13.9, 2.6, "$c(d)$", fontsize=6, ha="left")
    arrow(ax, right(plus), left(out))
    ax.text(14.2, 1.15, "$\\mu$", fontsize=6, ha="center")

    # legend
    lx, ly = 0.15, 7.0
    for i, (c, t) in enumerate([(FROZEN, "frozen"), (TRAINED, "trained (CMAA)"), (FITTED, "fitted by OLS")]):
        ax.add_patch(FancyBboxPatch((lx + i * 2.6, ly), 0.35, 0.22, boxstyle="round,pad=0.01", fc=c, ec=EDGE, lw=0.6))
        ax.text(lx + i * 2.6 + 0.5, ly + 0.11, t, fontsize=6.8, va="center")

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "cmaa.pdf", bbox_inches="tight")
    fig.savefig(OUT / "cmaa.png", bbox_inches="tight", dpi=200)
    print("wrote", OUT / "cmaa.pdf")


if __name__ == "__main__":
    main()
