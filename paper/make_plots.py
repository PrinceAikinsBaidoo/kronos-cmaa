"""Draw the paper's data figures from data/processed and results/.

Usage:
    python paper/make_plots.py

Writes paper/figures/rv_series.pdf and paper/figures/cumloss.pdf (and .png copies).
The cumulative loss figure checks that its mean losses equal the final runs' metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FINAL_TEST = {"BTCUSDT": "20261226T032445Z_final_btcusdt_test", "XAUUSD": "20261226T032453Z_final_xauusd_test"}

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1 to 3
PRETRAIN_END = pd.Timestamp("2024-06-30")
VAL_START, TEST_START = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})


def naive(idx: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    return idx.tz_localize(None) if idx.tz is not None else idx


def rv_series() -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.6), sharex=True)
    for ax, (asset, label, ann) in zip(axes, [("btcusdt", "BTC/USDT", 365), ("xauusd", "XAU/USD", 252)]):
        rv = pd.read_parquet(PROC / f"{asset}_daily_rv.parquet")
        rv = rv[~rv["low_quality"]]
        day = naive(rv.index)
        vol = 100 * np.sqrt(ann * rv["rv"].to_numpy())
        ax.axvspan(VAL_START, TEST_START, color="#f2f2f2", lw=0, zorder=0)
        ax.axvspan(TEST_START, day.max(), color="#e6e6e6", lw=0, zorder=0)
        ax.plot(day, vol, color=S1, lw=0.5, zorder=2)
        ax.axvline(PRETRAIN_END, color=TEXT2, lw=0.7, ls="--", zorder=3)
        ax.set_yscale("log")
        ax.set_ylabel("Annualised vol. (%)")
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.text(0.01, 0.95, label, transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=TEXT,
                fontweight="bold")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    top = axes[0]
    for x, s in [(pd.Timestamp("2021-01-01"), "Training"), (pd.Timestamp("2024-01-01"), "Validation"),
                 (pd.Timestamp("2025-12-15"), "Test")]:
        top.text(x, 1.04, s, transform=top.get_xaxis_transform(), ha="center", va="bottom", color=TEXT2)
    top.text(PRETRAIN_END, 1.17, "Kronos pretraining ends", transform=top.get_xaxis_transform(), ha="center",
             va="bottom", color=TEXT2, fontsize=7)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout(h_pad=0.6)
    save(fig, "rv_series")


def losses(f: np.ndarray, rv: np.ndarray) -> dict[str, np.ndarray]:
    x = rv / f
    return {"qlike": x - np.log(x) - 1, "mse_log": (np.log(rv) - np.log(f)) ** 2}


def cumloss() -> None:
    controls = [("cmaa_zero", "No news", S1), ("cmaa_shuffled", "Shuffled news", S2),
                ("har_dow_samewin_r21", "HAR + weekday", S3)]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 3.9), sharex="col")
    for j, (asset, label) in enumerate([("BTCUSDT", "BTC/USDT"), ("XAUUSD", "XAU/USD")]):
        run = RES / FINAL_TEST[asset]
        p = pd.read_parquet(run / "predictions.parquet")
        scores = json.loads((run / "metrics.json").read_text())["splits"]["all"]["scores"]
        day = naive(p.index)
        rv = p["rv"].to_numpy()
        lc = losses(p["cmaa"].to_numpy(), rv)
        for i, (loss, name) in enumerate([("qlike", "QLIKE"), ("mse_log", "MSE (log)")]):
            assert abs(lc[loss].mean() - scores["cmaa"][loss]) < 1e-9, (asset, loss)
            ax = axes[i, j]
            ax.axhline(0, color=TEXT2, lw=0.6)
            ends = []
            for key, lab, col in controls:
                lk = losses(p[key].to_numpy(), rv)[loss]
                assert abs(lk.mean() - scores[key][loss]) < 1e-9, (asset, key, loss)
                cum = np.cumsum(lk - lc[loss])
                ax.plot(day, cum, color=col, lw=1.2, label=lab)
                ends.append(cum[-1])
            ax.yaxis.grid(True, color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(label, fontsize=8.5, color=TEXT, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"Cum. {name} gain")
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, [f"CMAA vs {s.lower() if s != 'HAR + weekday' else s}" for s in labels], loc="lower center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.8)
    save(fig, "cumloss")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    rv_series()
    cumloss()
    print("wrote rv_series, cumloss")
