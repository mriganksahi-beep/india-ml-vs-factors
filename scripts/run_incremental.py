"""Investigations 2 (incremental value: residual IC) and 4 (where: liquidity, horizon).

Development period only, test years 2016-2023 (the walk-forward out-of-sample scores).
The 2024+ holdout is never loaded. Deterministic: no randomness except the seeded bootstrap
(imvf.research.metrics) and a seeded within-day shuffle placebo.

A. Residual IC. Each signal day, among that day's universe rows (all scored):
     score rank ~ 1 + control ranks (OLS, imvf.research.incremental.residualize_daily);
     residual IC = Spearman IC(residual, fwd_h).
   Control sets:
     base     = the four signed baselines: momentum=mom_12_1, reversal=-rev_1m, low_vol=-vol_60,
                illiquidity=illiq_60 (imvf.research.features.BASELINES)   <- headline (protocol)
     extended = base + high_52w, ma_200, max_ret_21                       <- secondary
   Missing control ranks are filled with 0.5 (share reported).
   Scores: score_{lgbm,ridge}_20 at fwd_20 (headline); _5 / _60 at fwd_5 / fwd_60 (secondary).
   Positive control: the pre-specified blend residualised the same way (should be ~0 on base).
   Also: IC of the blend on the same days and the daily IC difference score - blend.
B. Where: IC within liquidity terciles (liq_bucket, computed inside the bucket) at 20d;
   IC by horizon with the matching models; decay of the 20d scores against fwd_5/20/60.

The blend is the canonical one from scripts/run_baselines.py (build_signals), imported, not
reimplemented, and computed on the full development panel exactly as there.

Run:
  export IMVF_DATA_ROOT=...; PYTHONPATH=src python3 scripts/run_incremental.py [--no-log | --force-log]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from imvf.config import load_config, repo_path
from imvf.research.features import BASELINES, FEATURES
from imvf.research.incremental import FILL, residualize_daily
from imvf.research.metrics import block_bootstrap_ci, daily_ic, summarize_ic
from imvf.research.models import assert_scores_out_of_sample
from imvf.research.panel import LIQ_BUCKETS, load_research_panel
from imvf.research.trials import LOG, log_trial

INVESTIGATION = "2_4_incremental"
HORIZONS = (5, 20, 60)
HEADLINE = 20
MAIN_BLOCK = 60
YEAR_BLOCK = 20
TEST_YEARS = range(2016, 2024)
MODELS = ("lgbm", "ridge")
SCORES = [f"score_{m}_{h}" for h in HORIZONS for m in MODELS]
BASE_CONTROLS = list(BASELINES)                                   # signed baseline columns
EXTRA_CONTROLS = ["high_52w", "ma_200", "max_ret_21"]
CONTROL_SETS = {"base": BASE_CONTROLS, "extended": BASE_CONTROLS + EXTRA_CONTROLS}
SPOT_DATE = pd.Timestamp("2019-07-01")                            # same date as wave 1, fixed before results
EXITED = [("JPASSOCIAT", pd.Timestamp("2019-09-27")), ("UNITECH", pd.Timestamp("2018-09-28"))]
PLACEBO_SEED = 7

OUT = repo_path("results/incremental")


def horizon_of(score: str) -> int:
    return int(score.rsplit("_", 1)[1])


def load_build_signals():
    """Import build_signals from scripts/run_baselines.py (the canonical blend), without running it."""
    path = repo_path("scripts/run_baselines.py")
    spec = importlib.util.spec_from_file_location("run_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_signals


# ---------------------------------------------------------------- data
def load_frame() -> pd.DataFrame:
    cols = ["stock_id", "date", *FEATURES, *[f"fwd_{h}" for h in HORIZONS], "liq_bucket"]
    panel = load_research_panel("dev")[cols]          # development period only; holdout never touched
    print(f"panel dev: {len(panel):,} rows, {panel['date'].nunique()} days, "
          f"{panel['date'].min().date()}..{panel['date'].max().date()}")

    # canonical blend on the full dev panel (same daily cross-sections as run_baselines.py)
    sig = load_build_signals()(panel)
    panel = panel.join(sig[[*BASELINES, "blend", "blend_n_inputs"]])
    for name, (feat, sign) in BASELINES.items():       # signed baseline == sign * feature, row by row
        assert np.allclose(panel[name], sign * panel[feat], equal_nan=True)

    scores = pd.read_parquet(repo_path(load_config()["paths"]["interim"]) / "research" / "scores_dev.parquet")
    in_test = panel["date"].dt.year.isin(list(TEST_YEARS))
    print(f"panel rows in test years 2016-2023: {int(in_test.sum()):,}; score rows: {len(scores):,}")
    df = panel[in_test].merge(scores, on=["date", "stock_id"], how="outer", validate="1:1", indicator=True)
    counts = df["_merge"].value_counts().to_dict()
    print(f"merge panel(test years) x scores: {counts}")
    if counts.get("left_only", 0) or counts.get("right_only", 0):
        raise RuntimeError(f"panel and scores do not align row for row: {counts}")
    df = df.drop(columns="_merge").sort_values(["date", "stock_id"]).reset_index(drop=True)

    # out-of-sample: each row scored by its own test year's model, after that model's windows
    assert (df["test_year"] == df["date"].dt.year).all(), "test_year != date.year"
    win = pd.read_csv(repo_path("results/models/walkforward_windows.csv"))
    assert_scores_out_of_sample(df[["date", "stock_id", "test_year"]], win)
    print("out-of-sample assertions: test_year == date.year on all rows; "
          f"every row dated after its model's val_block_last ({len(win)} windows checked)")
    return df


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in SCORES + BASE_CONTROLS + EXTRA_CONTROLS + ["blend", "liq_bucket", "fwd_5", "fwd_20", "fwd_60"]:
        rows.append({"column": c, "rows": len(df), "share_valid": float(df[c].notna().mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- A. residual IC
def residual_ic(df: pd.DataFrame):
    """Residualise every score (and the blend, positive control) on each control set."""
    targets = SCORES + ["blend"]
    if df["blend"].isna().any():
        raise RuntimeError(f"blend missing on {int(df['blend'].isna().sum())} rows")
    resid, daily = {}, {}
    for cs, ctrl in CONTROL_SETS.items():
        res, d = residualize_daily(df, targets, ctrl, fill=FILL)
        resid[cs], daily[cs] = res, d
        fill_cells = d["n_filled"].sum() / (d["n_rows"].sum() * len(ctrl))
        fill_rows = d["n_rows_any_filled"].sum() / d["n_rows"].sum()
        per_col = df[ctrl].isna().mean().round(5).to_dict()
        print(f"[{cs}] controls {ctrl}: filled cells {fill_cells:.4%}, rows with >=1 filled {fill_rows:.4%}; "
              f"per control {per_col}; days {len(d)}; days skipped (<100 rows) {int(d[f'r2_{SCORES[0]}'].isna().sum())}")
    return resid, daily


def main(force_log: bool, no_log: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_frame()
    cov = coverage(df)
    print("\ncoverage (share of test-year universe rows):\n", cov.round(5).to_string(index=False))
    cov.to_csv(OUT / "coverage.csv", index=False, float_format="%.6f")

    resid, r2daily = residual_ic(df)
    trials = []          # (name, config, horizon, mean, lo, hi, notes)

    # ---- residual IC summary + by year + R^2
    summ, by_year, r2rows = [], [], []
    res_ic = {}
    for cs, ctrl in CONTROL_SETS.items():
        fill_rows = r2daily[cs]["n_rows_any_filled"].sum() / r2daily[cs]["n_rows"].sum()
        for s in SCORES + ["blend"]:
            hs = [horizon_of(s)] if s != "blend" else list(HORIZONS)
            for h in hs:
                lab = f"fwd_{h}"
                tmp = pd.DataFrame({"date": df["date"], "res": resid[cs][f"res_{s}"], "raw": df[s], lab: df[lab]})
                ic_res = daily_ic(tmp, "res", lab, verbose=False)
                ic_raw = daily_ic(tmp, "raw", lab, verbose=False)
                assert ic_res.index.equals(ic_raw.index)
                res_ic[(cs, s, h)] = ic_res
                sm = summarize_ic(ic_res, block=MAIN_BLOCK)
                raw = summarize_ic(ic_raw, block=MAIN_BLOCK)
                r2 = r2daily[cs].set_index("date")[f"r2_{s}"].reindex(ic_res.index)
                summ.append({"score": s, "control_set": cs, "horizon": h,
                             "role": "positive control" if s == "blend" else
                                     ("headline" if (h == HEADLINE and cs == "base") else "secondary"),
                             "raw_mean_ic": raw["mean_ic"], "raw_ci_low": raw["ci_low"], "raw_ci_high": raw["ci_high"],
                             "resid_mean_ic": sm["mean_ic"], "resid_ci_low": sm["ci_low"], "resid_ci_high": sm["ci_high"],
                             "resid_share_positive": sm["share_positive"], "days": sm["days"],
                             "mean_r2": float(r2.mean()), "share_rows_any_control_filled": fill_rows})
                trials.append((f"resid_{cs}_{s}_{h}", {"score": s, "controls": ctrl, "control_ranks": "daily pct",
                               "fill": FILL, "ols": "intercept, daily", "label": lab, "block": MAIN_BLOCK},
                               h, sm, "positive control (blend)" if s == "blend" else
                               ("headline residual IC" if (h == HEADLINE and cs == "base") else "secondary residual IC")))
                if s != "blend" or h == HEADLINE:
                    for y, x in ic_res.groupby(ic_res.index.year):
                        est, lo, hi = block_bootstrap_ci(x, block=YEAR_BLOCK)
                        raw_y = ic_raw[ic_raw.index.year == y].mean()
                        by_year.append({"score": s, "control_set": cs, "horizon": h, "year": y,
                                        "raw_mean_ic": raw_y, "resid_mean_ic": est, "ci_low": lo, "ci_high": hi,
                                        "days": len(x), "mean_r2": float(r2[r2.index.year == y].mean())})
        for s in SCORES + ["blend"]:
            r2 = r2daily[cs][f"r2_{s}"]
            r2y = r2daily[cs].assign(year=r2daily[cs]["date"].dt.year).groupby("year")[f"r2_{s}"].mean()
            r2rows.append({"score": s, "control_set": cs, "days": int(r2.notna().sum()), "mean_r2": r2.mean(),
                           "median_r2": r2.median(), "p05_r2": r2.quantile(0.05), "p95_r2": r2.quantile(0.95),
                           "min_r2": r2.min(), "max_r2": r2.max(),
                           **{f"mean_r2_{y}": v for y, v in r2y.items()}})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "residual_ic_summary.csv", index=False, float_format="%.6f")
    pd.DataFrame(by_year).to_csv(OUT / "residual_ic_by_year.csv", index=False, float_format="%.6f")
    r2tab = pd.DataFrame(r2rows)
    r2tab.to_csv(OUT / "score_on_baselines_r2.csv", index=False, float_format="%.6f")
    print("\nresidual IC summary:\n", summ.drop(columns=["raw_ci_low", "raw_ci_high"]).round(4).to_string(index=False))
    print("\nresidual IC by year (20d, base):\n", pd.DataFrame(by_year).query("horizon == 20 and control_set == 'base'")
          .pivot(index="year", columns="score", values="resid_mean_ic").round(4).to_string())
    print("\nR^2 of score rank on control ranks:\n",
          r2tab[["score", "control_set", "mean_r2", "median_r2", "p05_r2", "p95_r2"]].round(4).to_string(index=False))

    # ---- IC vs the blend on the same days
    vs = []
    for s in SCORES:
        h = horizon_of(s)
        lab = f"fwd_{h}"
        ic_s = daily_ic(df, s, lab, verbose=False)
        ic_b = daily_ic(df, "blend", lab, verbose=False)
        common = ic_s.index.intersection(ic_b.index)
        assert len(common) == len(ic_s) == len(ic_b), "score and blend IC days differ"
        diff = ic_s.loc[common] - ic_b.loc[common]
        a, b, d = (summarize_ic(x.loc[common] if x is not diff else x, block=MAIN_BLOCK) for x in (ic_s, ic_b, diff))
        vs.append({"score": s, "horizon": h, "days": len(common),
                   "score_mean_ic": a["mean_ic"], "score_ci_low": a["ci_low"], "score_ci_high": a["ci_high"],
                   "blend_mean_ic": b["mean_ic"], "blend_ci_low": b["ci_low"], "blend_ci_high": b["ci_high"],
                   "diff_mean": d["mean_ic"], "diff_ci_low": d["ci_low"], "diff_ci_high": d["ci_high"],
                   "diff_share_positive": d["share_positive"],
                   "role": "headline" if s == "score_lgbm_20" else "secondary"})
        trials.append((f"diff_{s}_minus_blend_{h}", {"a": s, "b": "blend", "label": lab, "block": MAIN_BLOCK},
                       h, d, "daily IC difference score - blend, same days"))
    vs = pd.DataFrame(vs)
    vs.to_csv(OUT / "ic_vs_blend.csv", index=False, float_format="%.6f")
    print("\nIC vs blend:\n", vs[["score", "horizon", "days", "score_mean_ic", "blend_mean_ic", "diff_mean",
                                  "diff_ci_low", "diff_ci_high"]].round(4).to_string(index=False))

    # ---- B1. liquidity terciles (20d, IC inside the bucket)
    print(f"\nliq_bucket missing on {int(df['liq_bucket'].isna().sum())} test-year rows (excluded from bucket ICs only)")
    lq = []
    for s in ["score_lgbm_20", "score_ridge_20", "blend"]:
        for b in LIQ_BUCKETS:
            sub = df[df["liq_bucket"] == b]
            ic = daily_ic(sub, s, "fwd_20", verbose=False)
            sm = summarize_ic(ic, block=MAIN_BLOCK)
            lq.append({"signal": s, "liq_bucket": b, **sm,
                       "median_names_per_day": float(sub.groupby("date").size().median())})
            trials.append((f"liq_{b}_{s}_20", {"signal": s, "liq_bucket": b, "label": "fwd_20", "block": MAIN_BLOCK},
                           20, sm, "IC within liquidity tercile; re-evaluation of an already-logged signal on a subset"))
    lq = pd.DataFrame(lq)
    lq.to_csv(OUT / "ic_by_liquidity.csv", index=False, float_format="%.6f")
    print("\nIC by liquidity (20d):\n", lq[["signal", "liq_bucket", "mean_ic", "ci_low", "ci_high", "days",
                                           "median_names_per_day"]].round(4).to_string(index=False))

    # ---- B2. horizon: matching models, blend, and decay of the 20d scores
    hz = []
    for h in HORIZONS:
        for s in [f"score_lgbm_{h}", f"score_ridge_{h}", "blend"]:
            sm = summarize_ic(daily_ic(df, s, f"fwd_{h}", verbose=False), block=MAIN_BLOCK)
            hz.append({"kind": "matching model" if s != "blend" else "blend", "signal": s, "label_horizon": h, **sm})
            if s == "blend":
                trials.append((f"hz_blend_{h}", {"signal": "blend", "label": f"fwd_{h}", "years": "2016-2023"}, h, sm,
                               "blend on test years only; re-evaluation of logged 2_baselines trial"))
    for s in ["score_lgbm_20", "score_ridge_20"]:
        for h in HORIZONS:
            sm = summarize_ic(daily_ic(df, s, f"fwd_{h}", verbose=False), block=MAIN_BLOCK)
            hz.append({"kind": "decay of 20d score", "signal": s, "label_horizon": h, **sm})
            if h != HEADLINE:
                trials.append((f"decay_{s}_fwd{h}", {"signal": s, "label": f"fwd_{h}"}, h, sm,
                               "20d score evaluated at another horizon (decay)"))
    hz = pd.DataFrame(hz)
    hz.to_csv(OUT / "ic_by_horizon.csv", index=False, float_format="%.6f")
    print("\nIC by horizon:\n", hz[["kind", "signal", "label_horizon", "mean_ic", "ci_low", "ci_high", "days"]]
          .round(4).to_string(index=False))

    trials += suspicion(df, resid, res_ic)
    validate(df, resid, res_ic, r2daily)

    # ---- trial log
    log_path = repo_path(LOG)
    already = log_path.exists() and (pd.read_csv(log_path)["investigation"] == INVESTIGATION).any()
    if no_log:
        print("\nTRIAL LOG: --no-log given; nothing appended")
    elif already and not force_log:
        print(f"\nTRIAL LOG: rows for {INVESTIGATION} already present; NOT appending again (use --force-log)")
    else:
        for name, cfg, h, sm, notes in trials:
            log_trial(INVESTIGATION, name, cfg, h, mean_ic=sm["mean_ic"], ci_low=sm["ci_low"],
                      ci_high=sm["ci_high"], notes=notes)
        print(f"\nTRIAL LOG: appended {len(trials)} rows to {LOG}")



# ---------------------------------------------------------------- suspicion checks (not trials; not logged)
def suspicion(df, resid, res_ic):
    print("\n================ SUSPICION CHECKS (20d residual IC, base controls) ================")
    sessions = pd.DatetimeIndex(sorted(df["date"].unique()))
    rng = np.random.default_rng(PLACEBO_SEED)
    rows = []
    for s in ["score_lgbm_20", "score_ridge_20"]:
        base = res_ic[("base", s, 20)]
        tmp = pd.DataFrame({"date": df["date"], "stock_id": df["stock_id"], "res": resid["base"][f"res_{s}"],
                            "fwd_20": df["fwd_20"]})
        # placebo: residual shuffled within each day
        tmp["shuf"] = tmp.groupby("date")["res"].transform(lambda x: rng.permutation(x.to_numpy()))
        shuf = daily_ic(tmp, "shuf", "fwd_20", verbose=False).mean()
        # one session staler: residual from the stock's previous row (previous session it was in the universe)
        tmp["stale"] = tmp.groupby("stock_id")["res"].shift(1)
        stale = daily_ic(tmp, "stale", "fwd_20", verbose=False).mean()
        # extreme labels removed
        ext = daily_ic(tmp[tmp["fwd_20"].abs() <= 0.5], "res", "fwd_20", verbose=False).mean()
        # non-overlapping days (every 20th session), ordinary t over 20 offsets
        ts = []
        for k in range(20):
            x = base.reindex(sessions[k::20]).dropna()
            ts.append((x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))))
        rows.append({"score": s, "base": base.mean(), "placebo_shuffled": shuf, "one_session_stale": stale,
                     "without_abs_fwd20_gt_50pct": ext, "nonoverlap_offset0_mean": ts[0][0], "nonoverlap_offset0_t": ts[0][1],
                     "nonoverlap_t_min": min(t for _, t in ts), "nonoverlap_t_max": max(t for _, t in ts)})
    sus = pd.DataFrame(rows)
    sus.to_csv(OUT / "suspicion_checks.csv", index=False, float_format="%.6f")
    print(sus.round(4).to_string(index=False))

    # Is the residual new information, or nonlinearity in / interactions among the KNOWN features?
    # Diagnostic control sets (not the protocol's residual IC; logged as diagnostics):
    #   base_cubic      4 baselines, ranks + rank^2 + rank^3
    #   extended_cubic  7 extended controls, cubic
    #   all10_linear    all 10 canonical features (the models' own inputs), linear in ranks
    #                   -> ridge is linear in these ranks, so its residual should be ~0 (positive control)
    #   all10_cubic     all 10 canonical features, cubic -> what is left is interactions / non-smooth shape
    #   base_rawscore   4 baselines, linear, but the RAW score is regressed (not its rank): separates the
    #                   effect of rank-transforming the score from the score's content
    diag_sets = {"base_cubic": (BASE_CONTROLS, 3, True), "extended_cubic": (BASE_CONTROLS + EXTRA_CONTROLS, 3, True),
                 "all10_linear": (list(FEATURES), 1, True), "all10_cubic": (list(FEATURES), 3, True),
                 "base_rawscore": (BASE_CONTROLS, 1, False)}
    targets = ["score_lgbm_20", "score_ridge_20", "blend"]
    diag, trials = [], []
    for name, (ctrl, deg, rank_scores) in diag_sets.items():
        res, d = residualize_daily(df, targets, ctrl, degree=deg, rank_scores=rank_scores)
        for s in targets:
            tmp = pd.DataFrame({"date": df["date"], "res": res[f"res_{s}"], "fwd_20": df["fwd_20"]})
            sm = summarize_ic(daily_ic(tmp, "res", "fwd_20", verbose=False), block=MAIN_BLOCK)
            diag.append({"score": s, "control_set": name, "degree": deg, "score_ranked": rank_scores,
                         "n_controls": len(ctrl),
                         "resid_mean_ic": sm["mean_ic"], "ci_low": sm["ci_low"], "ci_high": sm["ci_high"],
                         "share_positive": sm["share_positive"], "days": sm["days"],
                         "mean_r2": float(d[f"r2_{s}"].mean())})
            trials.append((f"resid_{name}_{s}_20", {"score": s, "controls": ctrl, "degree": deg,
                           "score_ranked": rank_scores, "fill": FILL,
                           "label": "fwd_20", "block": MAIN_BLOCK}, 20, sm, "suspicion diagnostic residual IC"))
    diag = pd.DataFrame(diag)
    diag.to_csv(OUT / "residual_ic_diagnostics.csv", index=False, float_format="%.6f")
    print("\nresidual IC, diagnostic control sets (20d):\n", diag.round(4).to_string(index=False))
    return trials


# ---------------------------------------------------------------- validation (independent routes)
def validate(df, resid, res_ic, r2daily):
    print("\n================ VALIDATION ================")
    # (2) spot-check: independent residual on SPOT_DATE via scipy rankdata + numpy lstsq, IC via spearmanr
    day = df[df["date"] == SPOT_DATE].copy()
    n = len(day)
    print(f"\n[spot-check] {SPOT_DATE.date()}: {n} rows, all dated {day['date'].unique()[0].date()}")
    for cs, ctrl in CONTROL_SETS.items():
        Xr = np.column_stack([stats.rankdata(day[c].to_numpy(), nan_policy="omit") / day[c].notna().sum()
                              if day[c].notna().all() else
                              np.where(day[c].isna(), FILL,
                                       stats.rankdata(day[c].fillna(np.inf)) / day[c].notna().sum())
                              for c in ctrl])
        X = np.column_stack([np.ones(n), Xr])
        for s in ["score_lgbm_20", "score_ridge_20"]:
            y = stats.rankdata(day[s].to_numpy()) / n
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            e = y - X @ beta
            pipe = resid[cs].loc[day.index, f"res_{s}"].to_numpy()
            ok = day["fwd_20"].notna().to_numpy()
            rho = stats.spearmanr(e[ok], day["fwd_20"].to_numpy()[ok]).statistic
            r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
            print(f"  [{cs}] {s}: max|resid_indep - resid_pipeline| = {np.abs(e - pipe).max():.2e}; "
                  f"spearmanr(resid, fwd_20) n={ok.sum()} scipy={rho:.10f} pipeline={res_ic[(cs, s, 20)].loc[SPOT_DATE]:.10f}; "
                  f"R2 indep={r2:.6f} pipeline={r2daily[cs].set_index('date').loc[SPOT_DATE, f'r2_{s}']:.6f}")
        print(f"     [{cs}] missing control values on this day: {day[ctrl].isna().sum().to_dict()}")
        print(f"     [{cs}] residual orthogonal to controls: max|X'e| = "
              f"{np.abs(X.T @ resid[cs].loc[day.index, 'res_score_lgbm_20'].to_numpy()).max():.2e}")
    # ridge is linear in its 10 input ranks: raw ridge score on those ranks must give R^2 = 1 (ranked: < 1)
    Rall = np.column_stack([np.ones(n)] + [day[f].rank(pct=True).fillna(FILL).to_numpy() for f in FEATURES])
    for lab, y in [("raw", day["score_ridge_20"].to_numpy()), ("ranked", stats.rankdata(day["score_ridge_20"]) / n)]:
        e = y - Rall @ np.linalg.lstsq(Rall, y, rcond=None)[0]
        print(f"  [rank-transform check] {SPOT_DATE.date()} {lab} score_ridge_20 on its 10 input ranks: "
              f"R2 = {1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum():.10f}")
    # (3) leakage: same-day only -> recompute the residual for SPOT_DATE from that day's rows alone
    alone, _ = residualize_daily(day, ["score_lgbm_20"], CONTROL_SETS["base"])
    print(f"\n[leakage] residual for {SPOT_DATE.date()} recomputed from ONLY that day's {n} rows "
          f"(dates in input: {sorted(day['date'].dt.date.unique())}): max diff vs full-panel run = "
          f"{np.abs(alone['res_score_lgbm_20'].to_numpy() - resid['base'].loc[day.index, 'res_score_lgbm_20'].to_numpy()).max():.2e}")
    print("  labels never enter residualize_daily (inputs: date, scores, controls only)")
    # blend: positive-control link to wave 1 (same daily IC as run_baselines.py on the same days)
    stored = pd.read_parquet(repo_path(load_config()["paths"]["interim"]) / "research" / "ic_daily_baselines.parquet")
    stored = stored.query("signal == 'blend' and horizon == 20").set_index("date")["ic"]
    mine = daily_ic(df, "blend", "fwd_20", verbose=False)
    print(f"  blend 20d daily IC vs stored wave-1 ic_daily_baselines on {len(mine)} days: "
          f"max diff {np.abs(mine - stored.reindex(mine.index)).max():.2e}")
    # (4) universe
    prices_path = repo_path(load_config()["paths"]["interim"]) / "prices.parquet"
    px = pq.read_table(prices_path, columns=["stock_id", "date"],
                       filters=[("stock_id", "in", [s for s, _ in EXITED])]).to_pandas()
    for sid, end in EXITED:
        rows = df.loc[df["stock_id"] == sid, "date"]
        traded = px[(px["stock_id"] == sid) & (px["date"] >= end) & (px["date"] <= df["date"].max())]
        print(f"\n[universe] {sid}: membership ends {end.date()} (exclusive); rows in analysis frame: {len(rows)}, "
              f"last {rows.max().date() if len(rows) else None}; rows on/after exit: {int((rows >= end).sum())}; "
              f"traded {len(traded)} sessions after exit to {df['date'].max().date()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-log", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    main(a.force_log, a.no_log)
    sys.exit(0)
