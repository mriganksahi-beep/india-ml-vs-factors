"""Investigations 1 and 3: walk-forward LightGBM vs ridge on the same rank inputs (development period only).

Deterministic: re-running reproduces every output. Reads only load_research_panel("dev");
the 2024+ holdout is never opened.

    IMVF_DATA_ROOT=... PYTHONPATH=src python3 scripts/run_models.py            # full run, logs trials
    ... scripts/run_models.py --no-log --years 2019 --horizons 20               # debug subset, no outputs logged

Outputs
  $IMVF_DATA_ROOT/interim/research/scores_dev.parquet, ic_daily_models.parquet, models/*.txt
  results/models/{ic_summary, ic_by_year, ic_diff_daily, feature_importance_gain, walkforward_windows,
                  ridge_alphas, ridge_coefs, ridge_fill_share, validation}.{csv,json}
"""
from __future__ import annotations

import argparse
import gc
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from imvf.config import repo_path
from imvf.research.features import FEATURES
from imvf.research.metrics import BLOCK, block_bootstrap_ci, daily_ic, summarize_ic
from imvf.research.models import (LGBM_EARLY_STOP, LGBM_MAX_ROUNDS, LGBM_PARAMS, RANK_COLS, RIDGE_ALPHAS,
                                  RIDGE_FILL, TEST_YEARS, VAL_SESSIONS, assert_scores_out_of_sample,
                                  cross_sectional_ranks, fit_lgbm, make_window, run_split, split_masks,
                                  window_record)
from imvf.research.panel import load_research_panel
from imvf.research.trials import log_trial

HORIZONS = (20, 5, 60)                   # headline first
PLACEBO_YEAR = 2019                      # fixed before any result was seen
PLACEBO_SEED = 7
SPOT_CHECK = [("RELIANCE", "2019-07-01"), ("UNITECH", "2017-03-01")]   # chosen before any result was seen
IC_CHECK_DATE = "2019-07-01"
EXITED_STOCK = ("UNITECH", "2018-09-28")   # membership spell 2010-01-01 .. 2018-09-28 (single spell)

INTERIM = repo_path("data/interim/research")
MODEL_DIR = INTERIM / "models"
RES = repo_path("results/models")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_inputs():
    panel = load_research_panel("dev")
    keep = ["stock_id", "date", *FEATURES, "fwd_5", "fwd_20", "fwd_60"]
    df = panel[keep].copy()
    del panel
    gc.collect()
    leak = [c for c in FEATURES if c.startswith(("fwd", "exit", "entry"))]
    assert not leak, f"label-like columns among inputs: {leak}"
    df = df.sort_values(["date", "stock_id"]).reset_index(drop=True)
    df = df.join(cross_sectional_ranks(df, FEATURES))
    for h in HORIZONS:
        df[f"t_{h}"] = df.groupby("date")[f"fwd_{h}"].rank(pct=True, method="average")
    return df


def coverage_report(df):
    test = df["date"].dt.year.isin(TEST_YEARS)
    cov = pd.DataFrame({"dev_all": df[RANK_COLS].notna().mean(), "test_years": df.loc[test, RANK_COLS].notna().mean()})
    cov["ridge_fill_share_test"] = 1 - cov["test_years"]
    log("rank-input coverage (share of universe stock-days with a value):\n" + cov.round(4).to_string())
    for h in HORIZONS:
        log(f"label fwd_{h} coverage in test years: {df.loc[test, f'fwd_{h}'].notna().mean():.4f}")
    return cov


def walk_forward(df, sessions, row_idx, horizons, years):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    scores = {f"score_{m}_{h}": np.full(len(df), np.nan) for h in horizons for m in ("lgbm", "ridge")}
    test_year = np.full(len(df), -1)
    windows, alphas, coefs, importance, fill = [], [], [], [], []
    for h in horizons:
        for year in years:
            t0 = time.time()
            w = make_window(sessions, year, h)
            res = run_split(df, row_idx, w, f"fwd_{h}", f"t_{h}")
            pos = res["test_pos"]
            assert np.isnan(scores[f"score_lgbm_{h}"][pos]).all(), "row scored twice"
            scores[f"score_lgbm_{h}"][pos] = res["score_lgbm"]
            scores[f"score_ridge_{h}"][pos] = res["score_ridge"]
            assert (test_year[pos] == -1).all() or (test_year[pos] == year).all()
            test_year[pos] = year
            n = {k: v for k, v in res["n"].items() if k != "fill_share_train"}
            rec = window_record(w, sessions, n)
            windows.append(rec)
            fill.append({"horizon": h, "test_year": year, "split": "train", **res["n"]["fill_share_train"]})
            for row in res["alpha_table"]:
                alphas.append({"horizon": h, "test_year": year, **row, "chosen": row["alpha"] == res["ridge"].alpha})
            coefs.append({"horizon": h, "test_year": year, "alpha": res["ridge"].alpha,
                          "intercept": res["ridge"].intercept, **dict(zip(FEATURES, res["ridge"].coef))})
            b = res["booster"]
            b.save_model(str(MODEL_DIR / f"lgbm_{h}_{year}.txt"), num_iteration=b.best_iteration)
            if h == 20:
                gain = b.feature_importance("gain", iteration=b.best_iteration)
                importance.append({"test_year": year, "best_iteration": b.best_iteration,
                                   **dict(zip(FEATURES, gain / gain.sum()))})
            log(f"h={h} {year}: train {rec['train_first']}..{rec['train_last']} (last exit {rec['train_last_label_exit']}) "
                f"| val {rec['val_first']}..{rec['val_last_signal']} (last exit {rec['val_last_label_exit']}, "
                f"block ends {rec['val_block_last']}) | test {rec['test_first']}..{rec['test_last']} | "
                f"n_tr={n['n_train']:,} n_va={n['n_val']:,} n_te={n['n_test']:,} best_iter={n['best_iteration']} "
                f"alpha={res['ridge'].alpha:g} [{time.time() - t0:.0f}s]")
            del res, b
            gc.collect()
    return scores, test_year, windows, alphas, coefs, importance, fill


def ic_tables(sc, horizons):
    daily, summary, by_year = [], [], []
    for h in horizons:
        for m in ("lgbm", "ridge"):
            ic = daily_ic(sc, f"score_{m}_{h}", f"fwd_{h}")
            daily.append(pd.DataFrame({"date": ic.index, "model": m, "horizon": h, "ic": ic.to_numpy()}))
            summary.append({"model": m, "horizon": h, **summarize_ic(ic)})
            for y, s in ic.groupby(ic.index.year):
                lo = hi = np.nan
                if len(s) >= 2 * BLOCK:
                    _, lo, hi = block_bootstrap_ci(s)
                by_year.append({"model": m, "horizon": h, "year": y, "mean_ic": s.mean(), "ci_low": lo,
                                "ci_high": hi, "days": len(s)})
    daily = pd.concat(daily, ignore_index=True)
    diffs = []
    for h in horizons:
        wide = daily[daily["horizon"] == h].pivot(index="date", columns="model", values="ic").dropna()
        d = (wide["lgbm"] - wide["ridge"]).rename("ic_diff")
        summary.append({"model": "lgbm_minus_ridge", "horizon": h, **summarize_ic(d)})
        diffs.append(pd.DataFrame({"date": d.index, "horizon": h, "lgbm_ic": wide["lgbm"].to_numpy(),
                                   "ridge_ic": wide["ridge"].to_numpy(), "ic_diff": d.to_numpy()}))
        for y, s in d.groupby(d.index.year):
            by_year.append({"model": "lgbm_minus_ridge", "horizon": h, "year": y, "mean_ic": s.mean(),
                            "ci_low": np.nan, "ci_high": np.nan, "days": len(s)})
    return daily, pd.DataFrame(summary), pd.DataFrame(by_year), pd.concat(diffs, ignore_index=True)


def placebo(df, sessions, row_idx):
    """lgbm_20 for PLACEBO_YEAR trained on fwd_20 shuffled within each day; IC against the real fwd_20."""
    rng = np.random.default_rng(PLACEBO_SEED)
    shuffled = df["fwd_20"].to_numpy().copy()
    for _, idx in df.groupby("date").indices.items():
        ok = idx[~np.isnan(shuffled[idx])]
        shuffled[ok] = shuffled[rng.permutation(ok)]
    frame = df[["date", *RANK_COLS]].assign(fwd_20=shuffled)
    frame["t_20"] = frame.groupby("date")["fwd_20"].rank(pct=True)
    w = make_window(sessions, PLACEBO_YEAR, 20)
    m = split_masks(row_idx, w)
    has_y = frame["t_20"].notna().to_numpy()
    tr, va, te = m["train"] & has_y, m["val"] & has_y, m["test"]
    X = frame[RANK_COLS].to_numpy()
    y = frame["t_20"].to_numpy()
    same_day_corr = np.corrcoef(y[tr], df["t_20"].to_numpy()[tr])[0, 1]
    b = fit_lgbm(X[tr], y[tr], X[va], y[va])
    pred = b.predict(X[te], num_iteration=b.best_iteration)
    test = df.loc[te, ["date", "fwd_20"]].assign(score=pred)
    n_const = int((test.groupby("date")["score"].nunique() <= 1).sum())
    ic = daily_ic(test, "score", "fwd_20")
    return {"year": PLACEBO_YEAR, "best_iteration": int(b.best_iteration), "n_pred_unique": int(np.unique(pred).size),
            "days_with_constant_score": n_const, "corr_shuffled_vs_real_target_train": float(same_day_corr),
            "mean_ic": float(ic.mean()), "days": int(len(ic)),
            "ci": list(block_bootstrap_ci(ic)) if len(ic) >= 2 * BLOCK else None}


def hand_rank(values: np.ndarray, x: float) -> float:
    """Percentile rank of x among the non-NaN values, ties averaged: (#below + (#equal + 1) / 2) / n."""
    v = values[~np.isnan(values)]
    if np.isnan(x):
        return np.nan
    return (np.sum(v < x) + (np.sum(v == x) + 1) / 2) / len(v)


def spot_checks(df, sc, coefs):
    raw = load_research_panel("dev")[["stock_id", "date", *FEATURES, "fwd_20"]]      # independent re-read
    out = []
    for stock, day in SPOT_CHECK:
        day = pd.Timestamp(day)
        if day.year not in set(sc["test_year"]):          # debug runs on a subset of years
            continue
        today = raw[raw["date"] == day]
        assert (today["stock_id"] == stock).sum() == 1, f"{stock} not in the universe on {day.date()}"
        x_raw = today.loc[today["stock_id"] == stock, FEATURES].iloc[0]
        ranks = np.array([hand_rank(today[f].to_numpy(dtype="float64"), float(x_raw[f])) for f in FEATURES])
        stored = sc[(sc["stock_id"] == stock) & (sc["date"] == day)].iloc[0]
        year = day.year
        booster = lgb.Booster(model_file=str(MODEL_DIR / f"lgbm_20_{year}.txt"))
        p_lgbm = float(booster.predict(ranks.reshape(1, -1))[0])
        c = coefs[(coefs["horizon"] == 20) & (coefs["test_year"] == year)].iloc[0]
        p_ridge = float(c["intercept"] + np.where(np.isnan(ranks), RIDGE_FILL, ranks) @ c[FEATURES].to_numpy(float))
        pipeline_ranks = df.loc[(df["stock_id"] == stock) & (df["date"] == day), RANK_COLS].iloc[0].to_numpy(float)
        out.append({"stock": stock, "date": str(day.date()), "n_universe": int(len(today)),
                    "raw_features": {f: float(x_raw[f]) for f in FEATURES},
                    "hand_ranks": dict(zip(FEATURES, np.round(ranks, 6).tolist())),
                    "max_abs_rank_diff_vs_pipeline": float(np.nanmax(np.abs(ranks - pipeline_ranks))),
                    "nan_pattern_matches": bool((np.isnan(ranks) == np.isnan(pipeline_ranks)).all()),
                    "lgbm_20_hand": p_lgbm, "lgbm_20_stored": float(stored["score_lgbm_20"]),
                    "ridge_20_hand": p_ridge, "ridge_20_stored": float(stored["score_ridge_20"])})
    del raw
    day = pd.Timestamp(IC_CHECK_DATE)
    d = sc[(sc["date"] == day)].dropna(subset=["score_lgbm_20", "fwd_20"])
    rho = spearmanr(d["score_lgbm_20"], d["fwd_20"]).statistic
    ic_pipe = daily_ic(sc[sc["date"] == day], "score_lgbm_20", "fwd_20", verbose=False).iloc[0]
    return out, {"date": IC_CHECK_DATE, "n": int(len(d)), "scipy_spearman": float(rho), "daily_ic": float(ic_pipe)}


def universe_check(sc):
    stock, exit_day = EXITED_STOCK
    exit_day = pd.Timestamp(exit_day)
    prices = pd.read_parquet(repo_path("data/interim/prices.parquet"), columns=["stock_id", "date"],
                             filters=[("stock_id", "==", stock)])
    s = sc[sc["stock_id"] == stock]
    return {"stock": stock, "membership_end": str(exit_day.date()),
            "traded_sessions_after_exit_through_2023": int(((prices["date"] > exit_day) &
                                                            (prices["date"] <= "2023-12-29")).sum()),
            "last_trade_date": str(prices["date"].max().date()),
            "scored_rows_2016_on": int(len(s)), "first_scored": str(s["date"].min().date()),
            "last_scored": str(s["date"].max().date()), "scored_rows_after_exit": int((s["date"] > exit_day).sum())}


def determinism_check(df, sessions, row_idx, sc):
    """Refit lgbm_20 for PLACEBO_YEAR with the real labels; scores must match the stored run exactly."""
    w = make_window(sessions, PLACEBO_YEAR, 20)
    res = run_split(df, row_idx, w, "fwd_20", "t_20")
    again = pd.Series(res["score_lgbm"], index=df.index[res["test_pos"]])
    stored = sc.set_index("panel_pos").loc[again.index, "score_lgbm_20"]
    return {"year": PLACEBO_YEAR, "max_abs_diff_lgbm_20": float(np.max(np.abs(again.to_numpy() - stored.to_numpy())))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true", help="debug run: write nothing to the trial log")
    ap.add_argument("--years", type=int, nargs="*", default=list(TEST_YEARS))
    ap.add_argument("--horizons", type=int, nargs="*", default=list(HORIZONS))
    args = ap.parse_args()
    full = args.years == list(TEST_YEARS) and sorted(args.horizons) == sorted(HORIZONS)
    RES.mkdir(parents=True, exist_ok=True)

    df = load_inputs()
    log(f"dev panel: {len(df):,} rows, {df['date'].nunique()} sessions, {df['stock_id'].nunique()} stocks")
    cov = coverage_report(df)
    sessions = pd.DatetimeIndex(sorted(df["date"].unique()))
    row_idx = sessions.get_indexer(df["date"])
    assert (row_idx >= 0).all()

    scores, test_year, windows, alphas, coefs, importance, fill = walk_forward(df, sessions, row_idx,
                                                                              args.horizons, args.years)
    is_test = test_year >= 0
    sc = df.loc[is_test, ["date", "stock_id", "fwd_5", "fwd_20", "fwd_60"]].copy()
    sc.insert(2, "test_year", test_year[is_test])
    for k, v in scores.items():
        sc[k] = v[is_test]
    sc["panel_pos"] = np.flatnonzero(is_test)
    wdf = pd.DataFrame(windows)
    for h in args.horizons:
        assert_scores_out_of_sample(sc, wdf[wdf["horizon"] == h])
    universe_test = df["date"].dt.year.isin(args.years)
    score_cov = {k: float(sc[k].notna().sum() / universe_test.sum()) for k in scores}
    log(f"score coverage of the {int(universe_test.sum()):,} test-year universe rows: {score_cov}")
    assert all(abs(v - 1) < 1e-12 for v in score_cov.values()), "a test-year universe row was not scored"

    daily, summary, by_year, diffs = ic_tables(sc, args.horizons)
    log("out-of-sample IC:\n" + summary.round(4).to_string(index=False))

    coefs_df = pd.DataFrame(coefs)
    suffix = "" if full else "_debug"
    sc_cols = ["date", "stock_id", "test_year", *[f"score_{m}_{h}" for m in ("lgbm", "ridge")
                                                  for h in sorted(args.horizons)]]
    sc_out = sc[sc_cols]                       # score_lgbm_5, _20, _60, score_ridge_5, _20, _60
    sc_out.to_parquet(INTERIM / f"scores_dev{suffix}.parquet", index=False)
    daily.to_parquet(INTERIM / f"ic_daily_models{suffix}.parquet", index=False)
    summary.to_csv(RES / f"ic_summary{suffix}.csv", index=False)
    by_year.to_csv(RES / f"ic_by_year{suffix}.csv", index=False)
    diffs.to_csv(RES / f"ic_diff_daily{suffix}.csv", index=False)
    pd.DataFrame(importance).to_csv(RES / f"feature_importance_gain{suffix}.csv", index=False)
    wdf.to_csv(RES / f"walkforward_windows{suffix}.csv", index=False)
    pd.DataFrame(alphas).to_csv(RES / f"ridge_alphas{suffix}.csv", index=False)
    coefs_df.to_csv(RES / f"ridge_coefs{suffix}.csv", index=False)
    fill_df = pd.DataFrame(fill)
    fill_test = cov[["ridge_fill_share_test"]].T.rename(columns=lambda c: c[2:]).assign(
        horizon="all", test_year="all", split="test_rows")
    pd.concat([fill_df, fill_test], ignore_index=True).to_csv(RES / f"ridge_fill_share{suffix}.csv", index=False)

    if not args.no_log:
        config = {"features": "10 canonical, daily pct ranks", "target": "daily pct rank of fwd_h",
                  "walk_forward": f"expanding, test years {args.years[0]}-{args.years[-1]}, val {VAL_SESSIONS} "
                                  "sessions, label-exit purge", "lgbm": {**LGBM_PARAMS, "max_rounds": LGBM_MAX_ROUNDS,
                                                                         "early_stop": LGBM_EARLY_STOP},
                  "ridge": {"alphas": list(RIDGE_ALPHAS), "fill": RIDGE_FILL, "select": "val mean daily IC"}}
        for _, r in summary[summary["model"] != "lgbm_minus_ridge"].iterrows():
            cfg = {k: v for k, v in config.items() if k != ("ridge" if r["model"] == "lgbm" else "lgbm")}
            log_trial("1_3_models", f"{r['model']}_{r['horizon']}", cfg, int(r["horizon"]), r["mean_ic"],
                      r["ci_low"], r["ci_high"], notes=f"out-of-sample dev {args.years[0]}-{args.years[-1]}")

    validation = {"score_coverage": score_cov, "rank_input_coverage": cov.round(5).to_dict()}
    if 20 in args.horizons and PLACEBO_YEAR in args.years:
        log("placebo (shuffled fwd_20 within day), determinism, spot checks ...")
        pl = placebo(df, sessions, row_idx)
        log(f"placebo: {pl}")
        if not args.no_log:
            log_trial("1_3_models", "lgbm_20_placebo", {"shuffled_label": "fwd_20 within day",
                      "year": PLACEBO_YEAR, "seed": PLACEBO_SEED}, 20, pl["mean_ic"],
                      *(pl["ci"][1:] if pl["ci"] else (None, None)), notes="placebo")
        validation["placebo"] = pl
        validation["determinism"] = determinism_check(df, sessions, row_idx, sc)
        validation["spot_checks"], validation["ic_recompute"] = spot_checks(df, sc, coefs_df)
    if full:
        validation["universe_check"] = universe_check(sc)
    (RES / f"validation{suffix}.json").write_text(json.dumps(validation, indent=2, default=str))
    log("validation:\n" + json.dumps({k: v for k, v in validation.items() if k != "rank_input_coverage"},
                                     indent=1, default=str))


if __name__ == "__main__":
    main()
