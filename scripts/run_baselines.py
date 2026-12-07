"""Investigation 2 (baseline half): IC of the pre-specified baseline factors, their blend,
and (diagnostic only) every canonical feature with its raw sign.

Development period only. The holdout is never loaded.

Signals (pre-specified, nothing fitted):
  momentum = mom_12_1, reversal = -rev_1m, low_vol = -vol_60, illiquidity = illiq_60
             (imvf.research.features.BASELINES)
  blend    = mean of the four signed baselines after a daily cross-sectional z-score
             (mean / std with ddof=1 over that day's universe rows with a value),
             z clipped at +/-3; if some baselines are missing for a stock-day the available
             ones are averaged (counted and printed); no baseline available -> NaN.
  diag_<f> = raw canonical feature f (diagnostic only).

Outputs (results/baselines/*.csv and interim/research/ic_daily_baselines.parquet) and
one trial-log row per signal x horizon. The trial log is append-only and feeds the
deflated Sharpe ratio, so if rows for investigation "2_baselines" already exist the
script does NOT append again (pass --force-log to override deliberately).

Run:
  export IMVF_DATA_ROOT=...; PYTHONPATH=src python3 scripts/run_baselines.py
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from imvf.config import load_config, repo_path
from imvf.research.features import BASELINES, FEATURES
from imvf.research.metrics import block_bootstrap_ci, daily_ic, summarize_ic
from imvf.research.panel import LIQ_BUCKETS, load_research_panel
from imvf.research.trials import LOG, log_trial

INVESTIGATION = "2_baselines"
HORIZONS = (5, 20, 60)
HEADLINE = 20
MAIN_BLOCK = 60
YEAR_BLOCK = 20
Z_CLIP = 3.0
NONOVERLAP_STEP = 20
MAIN_SIGNALS = list(BASELINES) + ["blend"]
DIAG_SIGNALS = [f"diag_{f}" for f in FEATURES]

OUT_DIR = repo_path("results/baselines")


def interim_research_dir():
    return repo_path(load_config()["paths"]["interim"]) / "research"


# ---------------------------------------------------------------- signals
def build_signals(panel: pd.DataFrame) -> pd.DataFrame:
    """Signal columns for every panel row. All inputs are canonical features of the same row (date t)."""
    sig = panel[["stock_id", "date"]].copy()
    for name, (feat, sign) in BASELINES.items():
        sig[name] = sign * panel[feat]

    # Blend: daily cross-sectional z-score of each signed baseline, clipped, then averaged.
    zcols = []
    for name in BASELINES:
        g = sig.groupby("date")[name]
        z = (sig[name] - g.transform("mean")) / g.transform("std")      # std ddof=1
        sig[f"z_{name}"] = z.clip(-Z_CLIP, Z_CLIP)
        zcols.append(f"z_{name}")
    n_avail = sig[zcols].notna().sum(axis=1)
    sig["blend"] = sig[zcols].mean(axis=1, skipna=True).where(n_avail > 0)
    sig["blend_n_inputs"] = n_avail

    for f in FEATURES:
        sig[f"diag_{f}"] = panel[f]
    return sig


def coverage_table(panel: pd.DataFrame, sig: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in MAIN_SIGNALS + DIAG_SIGNALS:
        row = {"signal": s, "universe_rows": len(sig), "share_valid": sig[s].notna().mean()}
        for h in HORIZONS:
            row[f"share_valid_with_fwd_{h}"] = (sig[s].notna() & panel[f"fwd_{h}"].notna()).mean()
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- IC
def nonoverlap(ic: pd.Series, sessions: pd.DatetimeIndex, offset: int) -> dict:
    """IC on signal days sessions[offset::20] only (non-overlapping 20-day labels), ordinary t-stat."""
    days = sessions[offset::NONOVERLAP_STEP]
    x = ic.reindex(days).dropna()
    n = len(x)
    mean, sd = float(x.mean()), float(x.std(ddof=1))
    return {"n_days": n, "mean_ic": mean, "std_ic": sd, "t_stat": mean / (sd / np.sqrt(n)),
            "share_positive": float((x > 0).mean())}


def main(force_log: bool, no_log: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["stock_id", "date", *FEATURES, *[f"fwd_{h}" for h in HORIZONS], "liq_bucket"]
    panel = load_research_panel("dev")[cols]          # development period only; holdout never touched
    print(f"panel dev: {len(panel):,} rows, {panel['date'].nunique()} days, "
          f"{panel['date'].min().date()}..{panel['date'].max().date()}")
    sessions = pd.DatetimeIndex(sorted(panel["date"].unique()))

    sig = build_signals(panel)
    nb = sig["blend_n_inputs"].value_counts().sort_index()
    print("blend inputs per stock-day:", nb.to_dict(),
          f"-> fewer than 4: {int((sig['blend_n_inputs'] < 4).sum()):,} "
          f"({(sig['blend_n_inputs'] < 4).mean():.2%}); zero (blend NaN): {int((sig['blend_n_inputs'] == 0).sum())}")
    cov = coverage_table(panel, sig)
    print("\ncoverage (share of universe rows):\n", cov.round(4).to_string(index=False))

    data = sig[["date", *MAIN_SIGNALS, *DIAG_SIGNALS]].copy()
    for h in HORIZONS:
        data[f"fwd_{h}"] = panel[f"fwd_{h}"].to_numpy()
    data["liq_bucket"] = panel["liq_bucket"].to_numpy()
    print(f"\nliq_bucket missing on {int(data['liq_bucket'].isna().sum())} rows (excluded from bucket ICs only)")

    # ---- headline table: every signal x horizon
    daily_rows, summary = [], []
    ic20 = {}
    for s in MAIN_SIGNALS + DIAG_SIGNALS:
        for h in HORIZONS:
            ic = daily_ic(data, s, f"fwd_{h}")
            if h == HEADLINE:
                ic20[s] = ic
            sm = summarize_ic(ic, block=MAIN_BLOCK)
            summary.append({"signal": s, "horizon": h, **sm,
                            "kind": "diagnostic" if s in DIAG_SIGNALS else "pre-specified"})
            daily_rows.append(pd.DataFrame({"date": ic.index, "signal": s, "horizon": h, "ic": ic.to_numpy()}))
    summ = pd.DataFrame(summary)
    summ[["signal", "horizon", "mean_ic", "ci_low", "ci_high", "days", "share_positive", "ic_std", "kind"]] \
        .to_csv(OUT_DIR / "ic_summary.csv", index=False, float_format="%.6f")
    ic_daily = pd.concat(daily_rows, ignore_index=True)
    ic_daily.to_parquet(interim_research_dir() / "ic_daily_baselines.parquet", index=False)
    print("\nIC summary:\n", summ.drop(columns="ic_std").round(4).to_string(index=False))

    # ---- 20d by calendar year (pre-specified signals)
    yr_rows = []
    for s in MAIN_SIGNALS:
        ic = ic20[s]
        for y, x in ic.groupby(ic.index.year):
            est, lo, hi = block_bootstrap_ci(x, block=YEAR_BLOCK)
            yr_rows.append({"signal": s, "year": y, "mean_ic": est, "ci_low": lo, "ci_high": hi,
                            "days": len(x), "share_positive": float((x > 0).mean())})
    yr = pd.DataFrame(yr_rows)
    yr.to_csv(OUT_DIR / "ic_by_year_20d.csv", index=False, float_format="%.6f")
    print("\nIC by year (20d):\n", yr.pivot(index="year", columns="signal", values="mean_ic").round(4).to_string())

    # ---- 20d within liquidity bucket (daily IC computed inside the bucket)
    lq_rows = []
    for b in LIQ_BUCKETS:
        sub = data[data["liq_bucket"] == b]
        for s in MAIN_SIGNALS:
            ic = daily_ic(sub, s, f"fwd_{HEADLINE}")
            sm = summarize_ic(ic, block=MAIN_BLOCK)
            lq_rows.append({"signal": s, "liq_bucket": b, **sm,
                            "median_names_per_day": float(sub.groupby("date").size().median())})
    lq = pd.DataFrame(lq_rows)
    lq.to_csv(OUT_DIR / "ic_by_liquidity_20d.csv", index=False, float_format="%.6f")
    print("\nIC by liquidity (20d):\n", lq[["signal", "liq_bucket", "mean_ic", "ci_low", "ci_high", "days"]]
          .round(4).to_string(index=False))

    # ---- 20d on non-overlapping signal days (offset 0 is the reported one; all 20 offsets shown as a range)
    no_rows = []
    for s in MAIN_SIGNALS:
        base = nonoverlap(ic20[s], sessions, 0)
        offs = pd.DataFrame([nonoverlap(ic20[s], sessions, k) for k in range(NONOVERLAP_STEP)])
        no_rows.append({"signal": s, "offset": 0, **base,
                        "all_offsets_mean_ic_min": offs["mean_ic"].min(), "all_offsets_mean_ic_max": offs["mean_ic"].max(),
                        "all_offsets_t_min": offs["t_stat"].min(), "all_offsets_t_max": offs["t_stat"].max()})
    no = pd.DataFrame(no_rows)
    no.to_csv(OUT_DIR / "ic_nonoverlap_20d.csv", index=False, float_format="%.6f")
    print("\nIC non-overlapping (20d, every 20th session):\n", no.round(4).to_string(index=False))

    # ---- trial log: one row per signal x horizon
    log_path = repo_path(LOG)
    already = log_path.exists() and (pd.read_csv(log_path)["investigation"] == INVESTIGATION).any()
    if no_log:
        print("\nTRIAL LOG: --no-log given (dry run); nothing appended")
    elif already and not force_log:
        print(f"\nTRIAL LOG: rows for {INVESTIGATION} already present in {LOG}; NOT appending again "
              f"(would double-count trials). Use --force-log to override.")
    else:
        for r in summary:
            s = r["signal"]
            if s in BASELINES:
                feat, sign = BASELINES[s]
                cfg, notes = {"feature": feat, "sign": sign}, "pre-specified baseline"
            elif s == "blend":
                cfg, notes = {"inputs": list(BASELINES), "z": "daily cs, ddof=1", "clip": Z_CLIP,
                              "missing": "mean of available"}, "pre-specified blend"
            else:
                cfg, notes = {"feature": s.removeprefix("diag_"), "sign": 1}, "diagnostic"
            cfg.update({"label": f"fwd_{r['horizon']}", "block": MAIN_BLOCK, "min_names": 100})
            log_trial(INVESTIGATION, s, cfg, r["horizon"], mean_ic=r["mean_ic"], ci_low=r["ci_low"],
                      ci_high=r["ci_high"], notes=notes)
        print(f"\nTRIAL LOG: appended {len(summary)} rows to {LOG}")

    validate(panel, sig, ic20, sessions)


# ---------------------------------------------------------------- validation (independent routes)
SPOT_DATES = [pd.Timestamp("2016-08-10"), pd.Timestamp("2021-03-10")]
LEAK_STOCKDAYS = [("RELIANCE", pd.Timestamp("2018-06-29")), ("JPASSOCIAT", pd.Timestamp("2017-11-15"))]
EXITED = ("JPASSOCIAT", pd.Timestamp("2019-09-27"))   # membership 'end' is exclusive


def validate(panel, sig, ic20, sessions):
    print("\n================ VALIDATION ================")
    # (2) spot-check: scipy spearmanr on the raw rows of one day vs the pipeline value
    print("\n[spot-check] 20d IC via scipy.stats.spearmanr on that day's rows vs pipeline daily_ic")
    for d in SPOT_DATES:
        rows = sig.loc[sig["date"] == d].join(panel.loc[panel["date"] == d, ["fwd_20"]])
        for s in ["momentum", "blend"]:
            ok = rows[[s, "fwd_20"]].dropna()
            rho = stats.spearmanr(ok[s], ok["fwd_20"]).statistic
            print(f"  {d.date()} {s:9s} n={len(ok)} scipy={rho:.10f} pipeline={ic20[s].loc[d]:.10f} "
                  f"diff={abs(rho - ic20[s].loc[d]):.2e}")

    # (3) leakage: recompute inputs and the label by hand from prices.parquet
    prices_path = repo_path(load_config()["paths"]["interim"]) / "prices.parquet"
    all_sessions = pd.DatetimeIndex(sorted(pq.read_table(prices_path, columns=["date"])
                                           .column("date").to_pandas().unique()))
    ids = sorted({s for s, _ in LEAK_STOCKDAYS} | {EXITED[0]})
    px = pq.read_table(prices_path, columns=["stock_id", "date", "adj_close", "ret", "turnover_inr"],
                       filters=[("stock_id", "in", ids)]).to_pandas().sort_values(["stock_id", "date"])
    print("\n[leakage] hand recomputation from prices.parquet (rows with date <= t only)")
    for sid, t in LEAK_STOCKDAYS:
        h = px[(px["stock_id"] == sid) & (px["date"] <= t)].reset_index(drop=True)
        # float64 explicitly: prices.parquet stores adj_close as float32 (compute_features casts too)
        ac, r, tv = (h[c].to_numpy(dtype="float64") for c in ("adj_close", "ret", "turnover_inr"))
        last60 = slice(len(h) - 60, len(h))
        amihud = np.where(tv[last60] > 0, np.abs(r[last60]) / (tv[last60] / 1e7), np.nan)
        hand = {"mom_12_1": ac[-22] / ac[-253] - 1, "rev_1m": ac[-1] / ac[-22] - 1,
                "vol_60": np.nanstd(r[last60], ddof=1), "illiq_60": np.log(np.nanmean(amihud))}
        prow = panel[(panel["stock_id"] == sid) & (panel["date"] == t)].iloc[0]
        srow = sig[(sig["stock_id"] == sid) & (sig["date"] == t)].iloc[0]
        print(f"  {sid} t={t.date()}: last input row date={h['date'].iloc[-1].date()}, "
              f"mom window rows {h['date'].iloc[-253].date()}..{h['date'].iloc[-22].date()}, "
              f"60-row window {h['date'].iloc[len(h) - 60].date()}..{h['date'].iloc[-1].date()}")
        for f, v in hand.items():
            print(f"     {f:9s} hand={v:.10f} panel={prow[f]:.10f} diff={abs(v - prow[f]):.2e}")
        # blend for this stock-day recomputed from that date's cross-section only
        day = sig[sig["date"] == t]
        zs = []
        for name, (feat, sign) in BASELINES.items():
            x = sign * panel.loc[panel["date"] == t, feat]
            z = float(np.clip((sign * prow[feat] - x.mean()) / x.std(ddof=1), -Z_CLIP, Z_CLIP))
            zs.append(z)
        print(f"     blend     hand={np.nanmean(zs):.10f} pipeline={srow['blend']:.10f} "
              f"(cross-section of {len(day)} rows, all dated {day['date'].unique()[0].date()})")
        # label: close t+1 -> close t+21 on the market-session calendar (stock price forward-filled)
        k = all_sessions.get_loc(t)
        t1, t21 = all_sessions[k + 1], all_sessions[k + 21]
        s_px = px[px["stock_id"] == sid].set_index("date")["adj_close"].astype("float64").reindex(all_sessions).ffill()
        lab = s_px.loc[t21] / s_px.loc[t1] - 1
        print(f"     fwd_20    hand={lab:.10f} panel={prow['fwd_20']:.10f} diff={abs(lab - prow['fwd_20']):.2e} (entry {t1.date()}, exit {t21.date()})")

    # (4) universe: a named stock that left the index and kept trading
    sid, end = EXITED
    in_panel = panel.loc[panel["stock_id"] == sid, "date"]
    traded_after = px[(px["stock_id"] == sid) & (px["date"] >= end) & (px["date"] <= panel["date"].max())]
    print(f"\n[universe] {sid}: membership spell ends {end.date()} (exclusive)")
    print(f"  panel rows: {len(in_panel)}, first {in_panel.min().date()}, last {in_panel.max().date()}; "
          f"rows on/after {end.date()}: {int((in_panel >= end).sum())}")
    print(f"  but it traded on {len(traded_after)} sessions in [{end.date()}, {panel['date'].max().date()}] "
          f"in prices.parquet -> excluded by the membership filter, not by missing data")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-log", action="store_true")
    ap.add_argument("--no-log", action="store_true", help="dry run: do not append to the trial log")
    a = ap.parse_args()
    main(a.force_log, a.no_log)
    sys.exit(0)
