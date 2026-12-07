"""Investigation 7 (robustness): three targeted checks on the development-period results.

Development period only (out-of-sample test years 2016-2023). Reads load_research_panel("dev"),
scores_dev.parquet and results/portfolios/period_returns.csv. The 2024+ holdout is never loaded.

A. Models against momentum alone, on identical days:
     daily IC(lgbm_20) - IC(mom_12_1), IC(ridge_20) - IC(mom_12_1) at fwd_20; mean with circular
     block-bootstrap CI (block 60, 2,000 resamples, seed 20261207) and by year.
     Portfolio level: per-period difference in net-base top-decile-minus-universe excess
     (lgbm - momentum, ridge - momentum), offset 0 and averaged across the 20 start offsets
     (period k of every offset averaged; block 6 periods).
B. Excluding 2018-2019 (signal-date years): 20d IC (lgbm, ridge, momentum, blend), residual IC of
   lgbm/ridge on the four base controls (imvf.research.incremental, unchanged), net-base excess;
   2016-2017 + 2020-2023 alongside the full period.
C. LightGBM validation block 252 sessions instead of 126 (scripts/run_models.py mirrored; only
   val_len changes), plus a labelled variant with a fixed number of rounds (median best_iteration
   of the original 20d run) and no early stopping, trained on the original training rows.
   Scores -> $IMVF_DATA_ROOT/interim/research/scores_dev_val252.parquet.

Run:
  IMVF_DATA_ROOT=... PYTHONPATH=src python scripts/run_robustness.py [--no-log | --force-log] [--parts A B C]
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from imvf.config import load_config, repo_path
from imvf.research.features import BASELINES, FEATURES
from imvf.research.incremental import FILL, residualize_daily
from imvf.research.metrics import BLOCK, N_BOOT, SEED, block_bootstrap_ci, daily_ic, summarize_ic
from imvf.research.models import (LGBM_PARAMS, RANK_COLS, TEST_YEARS, VAL_SESSIONS, assert_scores_out_of_sample,
                                  make_window, run_split, split_masks, window_record)
from imvf.research.portfolios import PERIODS_PER_YEAR
from imvf.research.robustness import (distinct_per_day, drop_years, fit_lgbm_fixed_rounds, offset_average,
                                      paired_difference)
from imvf.research.trials import LOG, log_trial

INVESTIGATION = "7_robustness"
H = 20
LABEL = "fwd_20"
EXCLUDED_YEARS = (2018, 2019)
YEAR_BLOCK = 20                      # by-year CIs (as in run_incremental.py)
PORT_BLOCK = 6                       # periods (as in run_portfolios.py)
VAL_LEN_NEW = 252
SPOT_DATE = pd.Timestamp("2019-07-01")            # same spot date as investigations 1-2, fixed beforehand
LEAK_YEAR = 2021                                  # the one-tree year; window printed for it
MIRROR_YEAR = 2021                                # val 126 refit must reproduce stored scores exactly
EXITED = ("UNITECH", pd.Timestamp("2018-09-28"))  # membership ends 2018-09-28
SIGNALS = {"lgbm_20": "score_lgbm_20", "ridge_20": "score_ridge_20", "momentum": "momentum", "blend": "blend"}

OUT = repo_path("results/robustness")
INTERIM = repo_path(load_config()["paths"]["interim"]) / "research"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, repo_path(f"scripts/{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ci_row(x: pd.Series, block: int) -> dict:
    est, lo, hi = block_bootstrap_ci(x, block=block)
    return {"mean": est, "ci_low": lo, "ci_high": hi, "n": int(len(x)), "share_positive": float((x > 0).mean())}


def by_year(x: pd.Series, block: int = YEAR_BLOCK) -> pd.DataFrame:
    rows = []
    for y, s in x.groupby(x.index.year):
        r = {"year": y, "mean": s.mean(), "ci_low": np.nan, "ci_high": np.nan, "n": len(s)}
        if len(s) >= 2 * block:
            _, r["ci_low"], r["ci_high"] = block_bootstrap_ci(s, block=block)
        rows.append(r)
    return pd.DataFrame(rows)


# ===================================================================== data
def load_ic_frame():
    """Test-year panel x OOS scores x canonical blend (run_incremental.load_frame, reused unchanged)."""
    df = load_script("run_incremental").load_frame()
    log(f"analysis frame: {len(df):,} rows, {df['date'].nunique()} days, "
        f"{df['date'].min().date()}..{df['date'].max().date()}")
    cov = {c: float(df[c].notna().mean()) for c in [*SIGNALS.values(), LABEL]}
    log(f"coverage (share of test-year universe rows with a value): {json.dumps({k: round(v, 5) for k, v in cov.items()})}")
    return df, cov


def daily_ics(df):
    ic = {}
    for name, col in SIGNALS.items():
        ic[name] = daily_ic(df, col, LABEL, verbose=True)
        n_nan_rows = int(df[col].isna().sum())
        log(f"IC {name}: {len(ic[name])} days; rows with NaN signal (excluded pairwise inside daily_ic): {n_nan_rows}")
    # check against the stored wave-1/2 daily ICs (they must match day for day)
    m = pd.read_parquet(INTERIM / "ic_daily_models.parquet").query("horizon == @H")
    b = pd.read_parquet(INTERIM / "ic_daily_baselines.parquet").query("horizon == @H")
    stored = {"lgbm_20": m[m["model"] == "lgbm"].set_index("date")["ic"],
              "ridge_20": m[m["model"] == "ridge"].set_index("date")["ic"],
              "momentum": b[b["signal"] == "momentum"].set_index("date")["ic"],
              "blend": b[b["signal"] == "blend"].set_index("date")["ic"]}
    check = {}
    for k, s in ic.items():
        st = stored[k].reindex(s.index)
        check[k] = {"days": len(s), "stored_missing": int(st.isna().sum()),
                    "max_abs_diff_vs_stored": float((s - st).abs().max())}
    log(f"recomputed vs stored daily IC: {check}")
    days = {k: set(v.index) for k, v in ic.items()}
    if len({frozenset(v) for v in days.values()}) != 1:
        raise RuntimeError(f"IC day sets differ across signals: { {k: len(v) for k, v in days.items()} }")
    return ic, check


# ===================================================================== A
def part_a(df, ic, pr, trials):
    log("================ A. models vs momentum alone ================")
    rows, years = [], []
    diffs = {}
    for m in ("lgbm_20", "ridge_20"):
        d = paired_difference(ic[m], ic["momentum"], f"{m}_minus_momentum")
        diffs[m] = d
        for period, x in (("2016-2023", d), ("ex_2018_2019", drop_years(d, EXCLUDED_YEARS)[0])):
            r = ci_row(x, BLOCK)
            rows.append({"level": "daily_ic", "comparison": f"{m} - momentum", "period": period,
                         "model_mean": ic[m].reindex(x.index).mean(), "momentum_mean": ic["momentum"].reindex(x.index).mean(),
                         **r})
            trials.append((f"ic_diff_{m}_minus_momentum_{period}", {"a": m, "b": "mom_12_1", "label": LABEL,
                           "block": BLOCK, "period": period}, H, r["mean"], r["ci_low"], r["ci_high"], None,
                           "daily IC difference, identical days" + ("" if period == "2016-2023" else
                                                                     "; subset re-evaluation")))
        yb = by_year(d)
        yb.insert(0, "comparison", f"{m} - momentum")
        years.append(yb)
    ic_tab = pd.DataFrame(rows)
    ic_years = pd.concat(years, ignore_index=True)
    log("daily IC difference vs momentum:\n" + ic_tab.round(4).to_string(index=False))
    log("by year (block 20 CI):\n" + ic_years.round(4).to_string(index=False))

    # spot check: one day's difference by scipy, independently of daily_ic
    day = df[df["date"] == SPOT_DATE]
    sp = {}
    for m in ("lgbm_20", "ridge_20", "momentum"):
        col = SIGNALS[m]
        ok = day[col].notna() & day[LABEL].notna()
        sp[m] = (float(stats.spearmanr(day.loc[ok, col], day.loc[ok, LABEL]).statistic), int(ok.sum()))
    spot = {"date": str(SPOT_DATE.date()), "scipy": sp,
            "lgbm_minus_mom_scipy": sp["lgbm_20"][0] - sp["momentum"][0],
            "lgbm_minus_mom_pipeline": float(diffs["lgbm_20"].loc[SPOT_DATE]),
            "ridge_minus_mom_scipy": sp["ridge_20"][0] - sp["momentum"][0],
            "ridge_minus_mom_pipeline": float(diffs["ridge_20"].loc[SPOT_DATE])}
    log(f"[spot-check] {spot}")

    # portfolio level
    port = pr[pr["variant"] == "all_universe"].pivot_table(index=["offset", "date"], columns="signal",
                                                            values="top_excess_net_base", aggfunc="first")
    if port.isna().any().any():
        raise RuntimeError(f"missing period returns: {port.isna().sum().to_dict()}")
    port = port.reset_index()
    prow, pyear, per_offset = [], [], []
    for m in ("lgbm_20", "ridge_20"):
        port[f"{m}_minus_momentum"] = port[m] - port["momentum"]
        col = f"{m}_minus_momentum"
        o0 = port[port["offset"] == 0].set_index("date")[col]
        avg, cnt = offset_average(port[["offset", "date", col]], col)
        for variant, x in (("offset 0", o0), ("mean of 20 offsets (by period k)", avg)):
            r = ci_row(x, PORT_BLOCK)
            prow.append({"level": "net_base_top_minus_universe", "comparison": f"{m} - momentum", "variant": variant,
                         "periods": r["n"], "mean_per_period": r["mean"], "ann": r["mean"] * PERIODS_PER_YEAR,
                         "ann_ci_low": r["ci_low"] * PERIODS_PER_YEAR, "ann_ci_high": r["ci_high"] * PERIODS_PER_YEAR,
                         "share_periods_positive": r["share_positive"]})
            trials.append((f"port_diff_{m}_minus_momentum_{'off0' if variant == 'offset 0' else 'offavg'}",
                           {"a": m, "b": "momentum", "portfolio": "top decile minus EW universe", "costs": "base",
                            "variant": variant, "block_periods": PORT_BLOCK}, H, None, None, None, None,
                           f"net-base excess difference ann {r['mean'] * PERIODS_PER_YEAR:.4f} "
                           f"[{r['ci_low'] * PERIODS_PER_YEAR:.4f}, {r['ci_high'] * PERIODS_PER_YEAR:.4f}]"))
        log(f"{m}-momentum offset-average: periods k=0..{len(cnt) - 1}, offsets per k min {cnt.min()} max {cnt.max()} "
            f"(k with fewer than 20: {int((cnt < 20).sum())})")
        yy = o0.groupby(o0.index.year).agg(["sum", "count"]).reset_index()
        yy.columns = ["year", "sum_of_period_diffs", "periods"]
        yy.insert(0, "comparison", f"{m} - momentum (offset 0)")
        pyear.append(yy)
        po = port.groupby("offset")[col].mean() * PERIODS_PER_YEAR
        per_offset.append({"comparison": f"{m} - momentum", "ann_min": po.min(), "ann_median": po.median(),
                           "ann_max": po.max(), "offsets_positive": int((po > 0).sum()), "offsets": len(po)})
    ptab = pd.DataFrame(prow)
    log("portfolio difference (net base, annualised = mean x 12.6):\n" + ptab.round(4).to_string(index=False))
    log("per-offset range:\n" + pd.DataFrame(per_offset).round(4).to_string(index=False))
    log("by year, offset 0:\n" + pd.concat(pyear).round(4).to_string(index=False))

    ic_tab.to_csv(OUT / "a_ic_diff_vs_momentum.csv", index=False, float_format="%.6f")
    ic_years.to_csv(OUT / "a_ic_diff_vs_momentum_by_year.csv", index=False, float_format="%.6f")
    ptab.to_csv(OUT / "a_portfolio_diff_vs_momentum.csv", index=False, float_format="%.6f")
    pd.DataFrame(per_offset).to_csv(OUT / "a_portfolio_diff_per_offset.csv", index=False, float_format="%.6f")
    pd.concat(pyear).to_csv(OUT / "a_portfolio_diff_by_year.csv", index=False, float_format="%.6f")
    pd.DataFrame({k: v for k, v in diffs.items()}).rename_axis("date").to_csv(
        OUT / "a_ic_diff_daily.csv", float_format="%.6f")
    return spot, port


# ===================================================================== B
def part_b(df, ic, port, trials):
    log("================ B. excluding 2018-2019 ================")
    rows = []
    for name in SIGNALS:
        x_ex, n_rm = drop_years(ic[name], EXCLUDED_YEARS)
        for period, x in (("2016-2023", ic[name]), ("ex_2018_2019", x_ex)):
            r = ci_row(x, BLOCK)
            rows.append({"metric": "raw_ic_20d", "signal": name, "period": period, **r})
        log(f"{name}: removed {n_rm} days of {EXCLUDED_YEARS}; kept {len(x_ex)}")
        trials.append((f"ic_{name}_ex2018_2019", {"signal": name, "label": LABEL, "years": "2016-17,2020-23",
                       "block": BLOCK}, H, rows[-1]["mean"], rows[-1]["ci_low"], rows[-1]["ci_high"], None,
                       "subset re-evaluation of an already-logged signal"))
    # residual IC, base controls; residualisation is per day, so residualising all days and then dropping
    # 2018-19 days is identical to residualising only the kept days
    base = list(BASELINES)
    res, r2d = residualize_daily(df, ["score_lgbm_20", "score_ridge_20"], base, fill=FILL)
    fill_rows = r2d["n_rows_any_filled"].sum() / r2d["n_rows"].sum()
    log(f"residualisation on {base}: rows with >=1 control filled with {FILL}: {fill_rows:.4%}; "
        f"days skipped (<100 rows): {int(r2d['r2_score_lgbm_20'].isna().sum())}")
    for s in ("score_lgbm_20", "score_ridge_20"):
        tmp = pd.DataFrame({"date": df["date"], "res": res[f"res_{s}"], LABEL: df[LABEL]})
        ric = daily_ic(tmp, "res", LABEL, verbose=True)
        for period, x in (("2016-2023", ric), ("ex_2018_2019", drop_years(ric, EXCLUDED_YEARS)[0])):
            r = ci_row(x, BLOCK)
            rows.append({"metric": "residual_ic_20d_base", "signal": s.replace("score_", ""), "period": period, **r})
        trials.append((f"resid_base_{s}_ex2018_2019", {"score": s, "controls": base, "fill": FILL,
                       "years": "2016-17,2020-23", "block": BLOCK}, H, rows[-1]["mean"], rows[-1]["ci_low"],
                       rows[-1]["ci_high"], None, "subset re-evaluation of an already-logged residual IC"))
    # portfolio: offset 0 and offset-average, by signal-date year. Period number k is assigned on the
    # full sample first, so dropping 2018-19 periods never shifts later periods across offsets.
    port = port.sort_values(["offset", "date"]).copy()
    port["k"] = port.groupby("offset").cumcount()
    for name in SIGNALS:
        o0 = port[port["offset"] == 0].set_index("date")[name]
        o0_ex, n_rm = drop_years(o0, EXCLUDED_YEARS)
        port_ex, n_rm_all = drop_years(port, EXCLUDED_YEARS, date_col="date")
        avg_full, _ = offset_average(port[["offset", "date", "k", name]], name)
        avg_ex, cnt_ex = offset_average(port_ex[["offset", "date", "k", name]], name)
        log(f"portfolio {name}: all offsets removed {n_rm_all} of {len(port)} periods; ex-2018-19 offset-average "
            f"has {len(avg_ex)} k-values, {int((cnt_ex < 20).sum())} of them with fewer than 20 offsets")
        for variant, period, x in (("offset 0", "2016-2023", o0), ("offset 0", "ex_2018_2019", o0_ex),
                                   ("mean of 20 offsets", "2016-2023", avg_full),
                                   ("mean of 20 offsets", "ex_2018_2019", avg_ex)):
            r = ci_row(x, PORT_BLOCK)
            rows.append({"metric": f"net_base_top_minus_universe_ann ({variant})", "signal": name, "period": period,
                         "mean": r["mean"] * PERIODS_PER_YEAR, "ci_low": r["ci_low"] * PERIODS_PER_YEAR,
                         "ci_high": r["ci_high"] * PERIODS_PER_YEAR, "n": r["n"], "share_positive": r["share_positive"]})
            if period == "ex_2018_2019" and variant == "offset 0":
                trials.append((f"port_{name}_ex2018_2019_off0", {"signal": name, "portfolio": "top decile minus EW "
                               "universe", "costs": "base", "years": "2016-17,2020-23 (signal date)"}, H, None, None,
                               None, None, f"subset re-evaluation; net base ann {rows[-1]['mean']:.4f} "
                               f"[{rows[-1]['ci_low']:.4f}, {rows[-1]['ci_high']:.4f}]"))
        log(f"portfolio {name}: offset 0 removed {n_rm} periods of {EXCLUDED_YEARS}, kept {len(o0_ex)}")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "b_ex_2018_2019.csv", index=False, float_format="%.6f")
    wide = tab.pivot_table(index=["metric", "signal"], columns="period", values=["mean", "ci_low", "ci_high"],
                           sort=False)
    log("full vs ex-2018-19:\n" + wide.round(4).to_string())
    return tab


# ===================================================================== C
def part_c(trials):
    log("================ C. LightGBM validation block 252 ================")
    rm = load_script("run_models")
    df = rm.load_inputs()                       # identical inputs to run_models.py (dev panel only)
    sessions = pd.DatetimeIndex(sorted(df["date"].unique()))
    row_idx = sessions.get_indexer(df["date"])
    assert (row_idx >= 0).all()
    log(f"dev panel: {len(df):,} rows, {len(sessions)} sessions {sessions[0].date()}..{sessions[-1].date()}")

    orig_imp = pd.read_csv(repo_path("results/models/feature_importance_gain.csv"))
    n_fixed = int(np.median(orig_imp["best_iteration"]))
    log(f"original 20d best_iteration by year: {dict(zip(orig_imp['test_year'], orig_imp['best_iteration']))}; "
        f"median = {np.median(orig_imp['best_iteration'])} -> fixed rounds {n_fixed}")

    stored = pd.read_parquet(INTERIM / "scores_dev.parquet", columns=["date", "stock_id", "test_year", "score_lgbm_20"])

    # mirror check: the 126-session refit through this script's loop reproduces the stored scores exactly
    w0 = make_window(sessions, MIRROR_YEAR, H)
    assert w0.val_first == w0.test_first - VAL_SESSIONS
    r0 = run_split(df, row_idx, w0, LABEL, "t_20")
    chk = df.iloc[r0["test_pos"]][["date", "stock_id"]].assign(s=r0["score_lgbm"]).merge(
        stored, on=["date", "stock_id"], validate="1:1")
    mirror = {"year": MIRROR_YEAR, "rows": len(chk), "best_iteration": int(r0["booster"].best_iteration),
              "max_abs_diff_vs_stored": float((chk["s"] - chk["score_lgbm_20"]).abs().max())}
    log(f"[mirror check] val 126 refit of {MIRROR_YEAR}: {mirror}")
    assert mirror["max_abs_diff_vs_stored"] == 0.0, "refit does not reproduce run_models.py"
    del r0, chk
    gc.collect()

    s252 = np.full(len(df), np.nan)
    sfix = np.full(len(df), np.nan)
    test_year = np.full(len(df), -1)
    windows, info = [], []
    X = df[RANK_COLS].to_numpy(dtype="float64")
    y = df["t_20"].to_numpy(dtype="float64")
    has_y = ~np.isnan(y)
    for year in TEST_YEARS:
        t0 = time.time()
        w = make_window(sessions, year, H, val_len=VAL_LEN_NEW)
        res = run_split(df, row_idx, w, LABEL, "t_20")
        pos = res["test_pos"]
        assert np.isnan(s252[pos]).all() and (test_year[pos] == -1).all(), "row scored twice"
        s252[pos] = res["score_lgbm"]
        test_year[pos] = year
        rec = window_record(w, sessions, {k: v for k, v in res["n"].items() if k != "fill_share_train"})
        windows.append(rec)
        # fixed-rounds variant: original (126) window's training rows, no validation, n_fixed rounds
        wo = make_window(sessions, year, H)
        m = split_masks(row_idx, wo)
        tr = m["train"] & has_y
        assert np.array_equal(np.flatnonzero(m["test"]), pos)
        bf = fit_lgbm_fixed_rounds(X[tr], y[tr], n_fixed)
        sfix[pos] = bf.predict(X[pos])
        info.append({"test_year": year, "best_iteration_val252": rec["best_iteration"],
                     "best_iteration_val126": int(orig_imp.set_index("test_year").loc[year, "best_iteration"]),
                     "fixed_rounds": n_fixed, "n_train_val252": rec["n_train"], "n_val_val252": rec["n_val"],
                     "n_train_fixed": int(tr.sum()), "ridge_alpha_val252_discarded": res["ridge"].alpha})
        log(f"{year}: train ..{rec['train_last']} (last exit {rec['train_last_label_exit']}) | val {rec['val_first']}.."
            f"{rec['val_last_signal']} (last exit {rec['val_last_label_exit']}, block ends {rec['val_block_last']}) | "
            f"test {rec['test_first']}..{rec['test_last']} | n_tr={rec['n_train']:,} n_va={rec['n_val']:,} "
            f"best_iter={rec['best_iteration']} | fixed {n_fixed} rounds on n_tr={int(tr.sum()):,} [{time.time() - t0:.0f}s]")
        del res, bf
        gc.collect()

    is_test = test_year >= 0
    sc = df.loc[is_test, ["date", "stock_id", LABEL]].copy()
    sc.insert(2, "test_year", test_year[is_test])
    sc["score_lgbm_20_val252"] = s252[is_test]
    sc["score_lgbm_20_fixed"] = sfix[is_test]
    wdf = pd.DataFrame(windows)
    assert_scores_out_of_sample(sc, wdf)
    orig_w = pd.read_csv(repo_path("results/models/walkforward_windows.csv")).query("horizon == @H")
    assert_scores_out_of_sample(sc, orig_w)         # fixed-rounds variant uses the original windows
    n_univ = int(df["date"].dt.year.isin(TEST_YEARS).sum())
    cov = {c: float(sc[c].notna().sum() / n_univ) for c in ("score_lgbm_20_val252", "score_lgbm_20_fixed")}
    log(f"out-of-sample assertions passed (val252 windows and original windows); coverage of {n_univ:,} rows: {cov}")
    assert all(abs(v - 1) < 1e-12 for v in cov.values())

    sc = sc.merge(stored.drop(columns="test_year"), on=["date", "stock_id"], how="left", validate="1:1")
    assert sc["score_lgbm_20"].notna().all()
    sc[["date", "stock_id", "test_year", "score_lgbm_20_val252", "score_lgbm_20_fixed"]].to_parquet(
        INTERIM / "scores_dev_val252.parquet", index=False)

    # IC, by year, differences vs the original on identical days
    ic = {c: daily_ic(sc, c, LABEL, verbose=True) for c in ("score_lgbm_20", "score_lgbm_20_val252", "score_lgbm_20_fixed")}
    rows, yrs = [], []
    for c in ("score_lgbm_20", "score_lgbm_20_val252", "score_lgbm_20_fixed"):
        r = summarize_ic(ic[c])
        rows.append({"series": c, **r})
        yb = by_year(ic[c])
        yb.insert(0, "series", c)
        yrs.append(yb)
    for c in ("score_lgbm_20_val252", "score_lgbm_20_fixed"):
        d = paired_difference(ic[c], ic["score_lgbm_20"], f"{c}_minus_orig")
        r = summarize_ic(d)
        rows.append({"series": f"{c} - score_lgbm_20", **r})
        yb = by_year(d)
        yb.insert(0, "series", f"{c} - score_lgbm_20")
        yrs.append(yb)
    tab = pd.DataFrame(rows)
    ytab = pd.concat(yrs, ignore_index=True)
    distinct = pd.DataFrame({c: distinct_per_day(sc, c) for c in ("score_lgbm_20", "score_lgbm_20_val252",
                                                                   "score_lgbm_20_fixed")})
    dyear = distinct.groupby(distinct.index.year).mean().round(1)
    rankcorr = sc.groupby("date").apply(lambda g: pd.Series({
        "val252": stats.spearmanr(g["score_lgbm_20"], g["score_lgbm_20_val252"]).statistic,
        "fixed": stats.spearmanr(g["score_lgbm_20"], g["score_lgbm_20_fixed"]).statistic}), include_groups=False)
    info = pd.DataFrame(info).merge(dyear.rename(columns=lambda c: f"distinct_per_day_{c}"),
                                    left_on="test_year", right_index=True)
    info = info.merge(rankcorr.groupby(rankcorr.index.year).mean().rename(columns=lambda c: f"rankcorr_vs_orig_{c}"),
                      left_on="test_year", right_index=True)
    log("IC summary:\n" + tab.round(4).to_string(index=False))
    log("IC by year:\n" + ytab.pivot(index="year", columns="series", values="mean").round(4).to_string())
    log("trees / distinct scores / rank corr by year:\n" + info.to_string(index=False))

    # validation: spot check, leakage window, universe
    day = sc[sc["date"] == SPOT_DATE].dropna(subset=[LABEL])
    spot = {"date": str(SPOT_DATE.date()), "n": len(day),
            "scipy": float(stats.spearmanr(day["score_lgbm_20_val252"], day[LABEL]).statistic),
            "pipeline": float(ic["score_lgbm_20_val252"].loc[SPOT_DATE])}
    leak = wdf[wdf["test_year"] == LEAK_YEAR].iloc[0].to_dict()
    sid, end = EXITED
    u = sc[sc["stock_id"] == sid]
    import pyarrow.parquet as pq
    px = pq.read_table(repo_path(load_config()["paths"]["interim"]) / "prices.parquet", columns=["stock_id", "date"],
                       filters=[("stock_id", "==", sid)]).to_pandas()
    uni = {"stock": sid, "membership_end": str(end.date()), "scored_rows": len(u),
           "last_scored": str(u["date"].max().date()), "rows_on_or_after_exit": int((u["date"] >= end).sum()),
           "traded_sessions_after_exit_to_2023_12_29": int(((px["date"] > end) & (px["date"] <= "2023-12-29")).sum())}
    log(f"[spot-check] {spot}\n[leakage window {LEAK_YEAR}] {leak}\n[universe] {uni}")

    tab.to_csv(OUT / "c_val252_ic_summary.csv", index=False, float_format="%.6f")
    ytab.to_csv(OUT / "c_val252_ic_by_year.csv", index=False, float_format="%.6f")
    info.to_csv(OUT / "c_val252_trees_by_year.csv", index=False, float_format="%.6f")
    wdf.to_csv(OUT / "c_val252_walkforward_windows.csv", index=False)
    for c, nm, note in (("score_lgbm_20_val252", "lgbm_20_val252", "NEW TRIAL: validation block 252 sessions "
                         "(pre-specified 126); not a replacement for the pre-specified result"),
                        ("score_lgbm_20_fixed", f"lgbm_20_fixed{n_fixed}", f"NEW TRIAL: fixed {n_fixed} rounds "
                         "(median best_iteration of original), no early stopping, original training rows")):
        r = tab.set_index("series").loc[c]
        cfg = {"lgbm": {**LGBM_PARAMS}, "walk_forward": "expanding 2016-2023, label-exit purge h+1",
               "val_len": VAL_LEN_NEW if "val252" in c else VAL_SESSIONS,
               "stopping": "early stop 100 on val l2" if "val252" in c else f"fixed {n_fixed} rounds"}
        trials.append((nm, cfg, H, r["mean_ic"], r["ci_low"], r["ci_high"], None, note))
        d = tab.set_index("series").loc[f"{c} - score_lgbm_20"]
        trials.append((f"{nm}_minus_lgbm_20", {"a": nm, "b": "lgbm_20", "label": LABEL, "block": BLOCK}, H,
                       d["mean_ic"], d["ci_low"], d["ci_high"], None, "daily IC difference vs original, identical days"))
    return {"mirror": mirror, "coverage": cov, "spot": spot, "leak_window": leak, "universe": uni, "n_fixed": n_fixed}


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--force-log", action="store_true")
    ap.add_argument("--parts", nargs="*", default=["A", "B", "C"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"bootstrap: block {BLOCK} days (IC), {PORT_BLOCK} periods (portfolios), {N_BOOT} resamples, seed {SEED}")
    trials, validation = [], {}
    if {"A", "B"} & set(a.parts):
        df, cov = load_ic_frame()
        ic, check = daily_ics(df)
        validation.update(coverage=cov, ic_vs_stored=check)
        pr = pd.read_csv(repo_path("results/portfolios/period_returns.csv"), parse_dates=["date"])
        spot, port = part_a(df, ic, pr, trials)
        validation["spot_a"] = spot
        if "B" in a.parts:
            part_b(df, ic, port, trials)
        del df
        gc.collect()
    if "C" in a.parts:
        validation["c"] = part_c(trials)
    with open(OUT / f"validation_{''.join(sorted(a.parts))}.json", "w") as fh:
        json.dump(validation, fh, indent=2, default=str)

    path = repo_path(LOG)
    already = path.exists() and (pd.read_csv(path)["investigation"] == INVESTIGATION).any()
    if a.no_log:
        log(f"TRIAL LOG: --no-log; {len(trials)} rows NOT appended")
    elif already and not a.force_log:
        log(f"TRIAL LOG: rows for {INVESTIGATION} already present; NOT appending (use --force-log)")
    else:
        for name, cfg, h, mean, lo, hi, sh, notes in trials:
            log_trial(INVESTIGATION, name, cfg, h, mean_ic=mean, ci_low=lo, ci_high=hi, sharpe_net=sh, notes=notes)
        log(f"TRIAL LOG: appended {len(trials)} rows to {LOG}")


if __name__ == "__main__":
    main()
    sys.exit(0)
