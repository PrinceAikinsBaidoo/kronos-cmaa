"""Generate the paper's results tables from results/ (README ground rule 1).

Usage:
    python paper/make_tables.py

Writes paper/tables/*.tex. Every number in these tables is read from a run's metrics.json;
nothing is typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"

FINAL = {
    ("test", "BTCUSDT"): "20261226T032445Z_final_btcusdt_test",
    ("test", "XAUUSD"): "20261226T032453Z_final_xauusd_test",
    ("val", "BTCUSDT"): "20261225T185458Z_final_btcusdt_val",
    ("val", "XAUUSD"): "20261225T185507Z_final_xauusd_val",
}
NAMES = {
    "har_log": "Log-HAR",
    "har_dow": "HAR + weekday",
    "har_dow_samewin": "HAR + weekday, news-window days",
    "har_dow_samewin_r21": "HAR + weekday, news-window days, 21-day refit",
    "har_dow_news_sent": "HAR + weekday + FinBERT sentiment",
    "har_dow_probe": "HAR + weekday + Kronos probe",
    "cmaa": "CMAA",
    "cmaa_zero": "CMAA, no news",
    "cmaa_shuffled": "CMAA, shuffled news",
    "cmaa_nokronos": "CMAA, no Kronos",
    "cmaa_meanpool": "CMAA, mean pooling",
}
ORDER = list(NAMES)
HYP = [("H1", "cmaa_vs_har_dow_samewin_r21", "beats HAR + weekday (same days)"),
       ("H2", "cmaa_vs_cmaa_zero", "beats no news"),
       ("H3", "cmaa_vs_cmaa_shuffled", "beats shuffled news"),
       ("H4", "cmaa_vs_har_dow_news_sent", "beats daily sentiment")]


def load(period: str, asset: str) -> dict:
    return json.loads((RES / FINAL[(period, asset)] / "metrics.json").read_text())


def fmt_p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def scores_table(period: str, split: str = "all") -> str:
    b, g = load(period, "BTCUSDT")["splits"][split], load(period, "XAUUSD")["splits"][split]
    cols = {}
    for key, res in [("b", b), ("g", g)]:
        for loss in ["qlike", "mse_log"]:
            vals = {m: res["scores"][m][loss] for m in ORDER if m in res["scores"]}
            cols[(key, loss)] = (vals, min(vals.values()))
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             rf" & \multicolumn{{2}}{{c}}{{BTC/USDT ($n={b['n']}$)}} & \multicolumn{{2}}{{c}}{{XAU/USD ($n={g['n']}$)}} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Model & QLIKE & MSE (log) & QLIKE & MSE (log) \\", r"\midrule"]
    for m in ORDER:
        if m not in b["scores"]:
            continue
        cells = []
        for key in ["b", "g"]:
            for loss in ["qlike", "mse_log"]:
                vals, best = cols[(key, loss)]
                s = f"{vals[m]:.4f}"
                cells.append(rf"\textbf{{{s}}}" if vals[m] == best else s)
        if m == "cmaa":
            lines.append(r"\midrule")
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def hypotheses_table(period: str, split: str = "all") -> str:
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{QLIKE (primary)} & \multicolumn{2}{c}{MSE (log), secondary} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}", r"Asset & Hypothesis & DM $p$ & Holm $p$ & DM $p$ & Holm $p$ \\", r"\midrule"]
    for asset, label in [("BTCUSDT", "BTC"), ("XAUUSD", "Gold")]:
        res = load(period, asset)["splits"][split]
        for i, (h, key, text) in enumerate(HYP):
            cells = []
            for loss in ["qlike", "mse_log"]:
                dm = res["primary"][f"{key}_{loss}"]
                hh = res[f"primary_holm_{loss}"][key]
                mark = r"$^\dagger$" if not hh["cmaa_lower"] else ""
                ph = fmt_p(hh["p_holm"])
                cells += [fmt_p(dm["p_value"]) + mark, rf"\textbf{{{ph}}}" if hh["holds"] else ph]
            lines.append(f"{label if i == 0 else ''} & {h}: CMAA {text} & " + " & ".join(cells) + r" \\")
        if asset == "BTCUSDT":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def mcs_table(period: str = "test", split: str = "all") -> str:
    b, g = load(period, "BTCUSDT")["splits"][split]["mcs"], load(period, "XAUUSD")["splits"][split]["mcs"]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{BTC/USDT} & \multicolumn{2}{c}{XAU/USD} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Model & QLIKE & MSE (log) & QLIKE & MSE (log) \\", r"\midrule"]
    for m in ORDER:
        cells = []
        for res in [b, g]:
            for loss in ["qlike", "mse_log"]:
                p = res[loss]["p_values"][m]
                s = f"{p:.3f}"
                cells.append(rf"\textbf{{{s}}}" if p >= res[loss]["alpha"] else s)
        lines.append(f"{NAMES[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def splits_table(period: str = "test") -> str:
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"Asset & Days & $n$ & HAR + wkd., same days & No news & Shuffled & CMAA \\", r"\midrule"]
    labels = {"all": "All", "no_outage": "Without GDELT outage", "high_news": "Top decile of headline volume",
              "high_vol": "Top third of base forecast"}
    for asset, label in [("BTCUSDT", "BTC"), ("XAUUSD", "Gold")]:
        m = load(period, asset)["splits"]
        for i, (s, text) in enumerate(labels.items()):
            sc = m[s]["scores"]
            vals = [sc[k]["qlike"] for k in ["har_dow_samewin_r21", "cmaa_zero", "cmaa_shuffled", "cmaa"]]
            best = min(vals)
            cells = [rf"\textbf{{{v:.4f}}}" if v == best else f"{v:.4f}" for v in vals]
            lines.append(f"{label if i == 0 else ''} & {text} & {m[s]['n']} & " + " & ".join(cells) + r" \\")
        if asset == "BTCUSDT":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


BASELINE_RUNS = {
    "BTCUSDT": ("20261222T151920Z_baselines_btcusdt_val", "20261223T164832Z_kronos_zs_kronos-small_btcusdt_val"),
    "XAUUSD": ("20261223T042258Z_baselines_xauusd_val", "20261223T164832Z_kronos_zs_kronos-small_xauusd_val"),
}
BASELINE_NAMES = {
    "naive_rw": "Random walk", "mean_22d": "22-day mean", "har_log": "Log-HAR",
    "garch11_t": "GARCH(1,1), Student-$t$", "gjr_garch11_t": "GJR-GARCH(1,1), Student-$t$",
    "egarch11_t": "EGARCH(1,1), Student-$t$", "kronos_zs": "Kronos-small, zero-shot",
}
SPLITS = [("Training", "2019-01-01", "2022-12-31"), ("Validation", "2023-01-01", "2024-12-31"),
          ("Test", "2025-01-01", None)]


def baselines_table() -> str:
    """Validation scores of the classical baselines and zero-shot Kronos (same days per asset)."""
    res = {}
    for asset, (base, zs) in BASELINE_RUNS.items():
        b = json.loads((RES / base / "metrics.json").read_text())["scores"]
        z = json.loads((RES / zs / "metrics.json").read_text())["all"]["scores"]
        assert b["har_log"]["n"] == z["har_log"]["n"] and abs(b["har_log"]["qlike"] - z["har_log"]["qlike"]) < 1e-12
        res[asset] = {**b, "kronos_zs": z["kronos_zs"]}
    nb, ng = res["BTCUSDT"]["har_log"]["n"], res["XAUUSD"]["har_log"]["n"]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             rf" & \multicolumn{{2}}{{c}}{{BTC/USDT ($n={nb}$)}} & \multicolumn{{2}}{{c}}{{XAU/USD ($n={ng}$)}} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Model & QLIKE & MSE (log) & QLIKE & MSE (log) \\", r"\midrule"]
    best = {(a, l): min(v[l] for v in res[a].values()) for a in res for l in ["qlike", "mse_log"]}
    for m, name in BASELINE_NAMES.items():
        cells = []
        for a in ["BTCUSDT", "XAUUSD"]:
            for l in ["qlike", "mse_log"]:
                v = res[a][m][l]
                cells.append(rf"\textbf{{{v:.4f}}}" if v == best[(a, l)] else f"{v:.4f}")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def data_table() -> str:
    """Days, volatility level and headline counts per split, from data/processed."""
    import numpy as np
    import pandas as pd

    proc = ROOT / "data" / "processed"
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Asset & Split & Days & Scored & Ann.\ vol.\ (\%) & Headlines & Median per day \\", r"\midrule"]
    for asset, label, ann in [("btcusdt", "BTC/USDT", 365), ("xauusd", "XAU/USD", 252)]:
        rv = pd.read_parquet(proc / f"{asset}_daily_rv.parquet")
        nw = pd.read_parquet(proc / f"news_daily_{asset}.parquet")
        assert rv.index.equals(nw.index)
        day = rv.index.tz_localize(None) if rv.index.tz is not None else rv.index
        first_news = day[(nw["n_headlines"] > 0).to_numpy()].min()
        for i, (split, start, end) in enumerate(SPLITS):
            sel = (day >= pd.Timestamp(start)) & ((day <= pd.Timestamp(end)) if end else True)
            r, n = rv[sel], nw[sel]
            scored = r[~r["low_quality"]]
            vol = 100 * np.sqrt(ann * scored["rv"].mean())
            covered = n[(day[sel] >= first_news) & ~n["news_missing"].to_numpy()]
            lines.append(f"{label if i == 0 else ''} & {split} & {len(r):,} & {len(scored):,} & {vol:.1f} & "
                         f"{int(n['n_headlines'].sum()):,} & {covered['n_headlines'].median():.0f} \\\\")
        if asset == "btcusdt":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "data_summary": data_table(),
        "val_baselines": baselines_table(),
        "test_scores": scores_table("test"),
        "test_hypotheses": hypotheses_table("test"),
        "test_mcs": mcs_table("test"),
        "test_splits": splits_table("test"),
        "val_scores": scores_table("val"),
        "val_hypotheses": hypotheses_table("val"),
    }
    for name, tex in tables.items():
        (OUT / f"{name}.tex").write_text(f"% generated by paper/make_tables.py from results/; do not edit\n{tex}\n")
    print("wrote", ", ".join(tables))


if __name__ == "__main__":
    main()
