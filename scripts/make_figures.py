"""Figures for the README working paper. Reads only the committed CSVs in results/.

    python scripts/make_figures.py        # writes results/figures/*.png
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures"

BLUE, ORANGE, LIGHT, INK, INK2, SURF, GRID = "#2a78d6", "#eb6834", "#a9c8ef", "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})
LABEL = {"lgbm_20": "LightGBM", "ridge_20": "Ridge", "momentum": "Momentum", "blend": "Factor blend"}


def row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        m &= (df[k] == v).to_numpy()
    if m.sum() != 1:
        raise ValueError(f"expected one row for {kw}, found {m.sum()}")
    return df[m].iloc[0]


def staircase(ax):
    """LightGBM 20d IC as more known information is removed each day."""
    models = pd.read_csv(RES / "models/ic_summary.csv")
    resid = pd.read_csv(RES / "incremental/residual_ic_summary.csv")
    diag = pd.read_csv(RES / "incremental/residual_ic_diagnostics.csv")
    raw = row(models, model="lgbm", horizon=20)
    steps = [
        ("Raw score", raw.mean_ic, raw.ci_low, raw.ci_high),
        ("After 4 classic factors", *row(resid, score="score_lgbm_20", control_set="base")[["resid_mean_ic", "resid_ci_low", "resid_ci_high"]]),
        ("After 7 known features", *row(resid, score="score_lgbm_20", control_set="extended")[["resid_mean_ic", "resid_ci_low", "resid_ci_high"]]),
        ("After all 10 inputs,\ncurved effects allowed", *row(diag, score="score_lgbm_20", control_set="all10_cubic")[["resid_mean_ic", "ci_low", "ci_high"]]),
    ]
    floor = row(diag, score="score_ridge_20", control_set="all10_linear").resid_mean_ic
    y = np.arange(len(steps))[::-1]
    m = np.array([s[1] for s in steps]); lo = np.array([s[2] for s in steps]); hi = np.array([s[3] for s in steps])
    ax.barh(y, m, height=0.55, color=[BLUE, BLUE, BLUE, LIGHT], zorder=3)
    ax.errorbar(m, y, xerr=[m - lo, hi - m], fmt="none", ecolor=INK, capsize=4, lw=1.1, zorder=4)
    ax.axvspan(0, floor, color=GRID, zorder=1)
    ax.set_ylim(-0.95, len(steps) - 0.5)
    ax.text(0.0008, -0.68, f"Shaded: the floor of the test ({floor:.3f}), what a linear model scores against its own inputs", va="center", fontsize=8, color=INK2)
    for yi, v, h in zip(y, m, hi):
        ax.text(h + 0.003, yi, f"{v:.3f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(y, [s[0] for s in steps])
    ax.set_xlim(0, 0.115)
    ax.set_xlabel("Mean daily rank correlation with next 20-day return (IC)")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_title("LightGBM's signal, as known information is removed", loc="left", color=INK, fontsize=11)


def costs(ax):
    """Top decile minus equal-weight universe, annualised, gross and net of base Indian costs."""
    perf = pd.read_csv(RES / "portfolios/performance_summary.csv")
    sigs = ["lgbm_20", "ridge_20", "momentum", "blend"]
    x = np.arange(len(sigs))
    g = [row(perf, signal=s, portfolio="top_minus_universe", scenario="gross").ann_return * 100 for s in sigs]
    nb = [row(perf, signal=s, portfolio="top_minus_universe", scenario="base") for s in sigs]
    n = np.array([r.ann_return for r in nb]) * 100
    lo = np.array([r.mean_ci_low for r in nb]) * 12.6 * 100
    hi = np.array([r.mean_ci_high for r in nb]) * 12.6 * 100
    ax.bar(x - 0.19, g, width=0.36, color=LIGHT, zorder=3, label="Before costs")
    ax.bar(x + 0.19, n, width=0.36, color=[BLUE if v >= 0 else ORANGE for v in n], zorder=3, label="After costs")
    ax.errorbar(x + 0.19, n, yerr=[n - lo, hi - n], fmt="none", ecolor=INK, capsize=4, lw=1.1, zorder=4)
    for xi, v in zip(x, n):
        ax.text(xi + 0.19, -7.6, f"{v:+.1f}%", ha="center", color=INK, fontsize=9)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [LABEL[s] for s in sigs])
    ax.set_ylim(-8.5, 15)
    ax.set_ylabel("Return above the index, % a year")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("Top 10% of stocks vs the index, 2016–2023", loc="left", color=INK, fontsize=11)


def hero():
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    staircase(ax[0]); costs(ax[1])
    fig.text(0.01, 0.01, "Vertical and horizontal lines show 95% confidence intervals (block bootstrap). Costs: Indian taxes, "
             "charges and an impact estimate by liquidity, about 0.18–0.53% per side. Development period only.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "hero.png", dpi=160)
    plt.close(fig)


def by_year():
    ic = pd.read_csv(RES / "stability/ic_by_year.csv", dtype={"year": str})
    pb = pd.read_csv(RES / "stability/portfolio_by_year.csv", dtype={"year": str})
    years = [str(y) for y in range(2016, 2024)]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
    for k, (s, c) in enumerate([("lgbm_20", BLUE), ("momentum", ORANGE)]):
        d = ic[ic.signal == s].set_index("year").loc[years]
        x = np.arange(len(years)) + (k - 0.5) * 0.36
        ax[0].bar(x, d.mean_ic, width=0.36, color=c, zorder=3, label=LABEL[s])
        ax[0].errorbar(x, d.mean_ic, yerr=[d.mean_ic - d.ci_low, d.ci_high - d.mean_ic], fmt="none", ecolor=INK, capsize=2, lw=0.8, zorder=4)
        p = pb[pb.signal == s].set_index("year").loc[years]
        ax[1].bar(x, p.net_base_excess_sum * 100, width=0.36, color=c, zorder=3, label=LABEL[s])
    for a in ax:
        a.axvspan(1.5, 3.5, color=GRID, zorder=0, alpha=0.7)
        a.axhline(0, color=INK2, lw=0.8)
        a.set_xticks(np.arange(len(years)), [str(y) for y in years])
        a.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        a.legend(frameon=False, fontsize=9, loc="upper right")
    ax[0].set_ylabel("Mean daily IC, 20-day horizon")
    ax[0].set_title("Predictive power by year (2018–19 shaded)", loc="left", color=INK, fontsize=11)
    ax[1].set_ylabel("Return above the index after costs, % in the year")
    ax[1].set_title("Top 10% vs the index after costs, by year", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "by_year.png", dpi=160)
    plt.close(fig)


def liquidity():
    liq = pd.read_csv(RES / "incremental/ic_by_liquidity.csv")
    sigs = [("score_lgbm_20", "LightGBM", BLUE), ("score_ridge_20", "Ridge", LIGHT), ("blend", "Factor blend", ORANGE)]
    buckets = [("low", "Least liquid third"), ("mid", "Middle third"), ("high", "Most liquid third")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (s, name, c) in enumerate(sigs):
        d = liq[liq.signal == s].set_index("liq_bucket").loc[[b for b, _ in buckets]]
        x = np.arange(3) + (k - 1) * 0.26
        ax.bar(x, d.mean_ic, width=0.26, color=c, zorder=3, label=name)
        ax.errorbar(x, d.mean_ic, yerr=[d.mean_ic - d.ci_low, d.ci_high - d.mean_ic], fmt="none", ecolor=INK, capsize=3, lw=0.9, zorder=4)
    ax.set_xticks(np.arange(3), [b for _, b in buckets])
    ax.set_ylabel("Mean daily IC, 20-day horizon")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("The models' advantage is in the least liquid stocks", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "liquidity.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    hero(); by_year(); liquidity()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
