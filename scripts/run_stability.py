"""Investigation 6 (stability): IC and net portfolio returns by calendar year, and the deflated
Sharpe ratio counting the trials in results/trial_log.csv.

Development period only. Inputs are outputs of earlier investigations (already out of sample):
  interim/research/ic_daily_models.parquet, ic_daily_baselines.parquet   (daily 20d Spearman IC)
  results/portfolios/period_returns.csv                                (20d period returns)
  results/trial_log.csv                                                (trial accounting)
  scores_dev.parquet + panel_dev (dev) for the spot checks only.
The holdout is never loaded.

Outputs: results/stability/*.csv. Trial log: re-evaluation rows under "6_stability" (marked
dependent); if such rows already exist nothing is appended unless --force-log.

Run:
  IMVF_DATA_ROOT=... PYTHONPATH=src python scripts/run_stability.py [--no-log] [--force-log]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from imvf.config import load_config, repo_path
from imvf.research.metrics import N_BOOT, SEED, block_bootstrap_ci
from imvf.research.panel import load_research_panel
from imvf.research.portfolios import PERIODS_PER_YEAR, sharpe_stat
from imvf.research.stability import (EULER_GAMMA, bootstrap_mean_diff, by_year, deflated_sharpe,
                                     expected_max_sharpe)
from imvf.research.trials import LOG, log_trial

INVESTIGATION = "6_stability"
START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2023-12-29")
YEARS = list(range(2016, 2024))
YEAR_BLOCK = 20          # block for per-year IC CIs (~250 obs per year; one label horizon)
HALF_BLOCK = 60          # protocol block for the 2016-19 vs 2020-23 difference (~980 obs per half)
SIGNALS = ["lgbm_20", "ridge_20", "momentum", "blend"]
OUT = repo_path("results/stability")
PORTFOLIO_TYPES = ["top_minus_universe", "long_only_top", "long_short"]


def interim():
    return repo_path(load_config()["paths"]["interim"]) / "research"


# ---------------------------------------------------------------- 1. IC by year
def load_ic() -> pd.DataFrame:
    m = pd.read_parquet(interim() / "ic_daily_models.parquet")
    b = pd.read_parquet(interim() / "ic_daily_baselines.parquet")
    m = m[m.horizon == 20]
    b = b[(b.horizon == 20) & b.signal.isin(["momentum", "blend"])]
    wide = pd.concat([m.pivot(index="date", columns="model", values="ic").rename(columns=lambda c: f"{c}_20"),
                      b.pivot(index="date", columns="signal", values="ic")], axis=1, sort=True)
    n_all = len(wide)
    wide = wide[(wide.index >= START) & (wide.index <= END)]
    print(f"IC: {n_all} dates in the union, {len(wide)} in 2016-01-01..2023-12-29 "
          f"({n_all - len(wide)} baseline-only 2014-15 dates removed)")
    nan = wide[SIGNALS].isna().sum()
    print(f"IC NaN counts on 2016-2023 dates (not dropped silently; any NaN raises): {nan.to_dict()}")
    if nan.any():
        raise ValueError("signals do not share the same IC days")
    return wide[SIGNALS]


def ic_by_year(ic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SIGNALS:
        for y, v in by_year(ic[s], ic.index, YEARS).items():
            est, lo, hi = block_bootstrap_ci(v, block=YEAR_BLOCK)
            rows.append({"signal": s, "year": y, "days": len(v), "first": v.index.min().date(),
                         "last": v.index.max().date(), "mean_ic": est, "ci_low": lo, "ci_high": hi,
                         "share_positive": float((v > 0).mean())})
        est, lo, hi = block_bootstrap_ci(ic[s])
        rows.append({"signal": s, "year": "all", "days": len(ic), "first": ic.index.min().date(),
                     "last": ic.index.max().date(), "mean_ic": est, "ci_low": lo, "ci_high": hi,
                     "share_positive": float((ic[s] > 0).mean())})
    return pd.DataFrame(rows)


def ic_stability(ic: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SIGNALS:
        first = ic.loc[ic.index.year <= 2019, s]
        second = ic.loc[ic.index.year >= 2020, s]
        est, lo, hi = bootstrap_mean_diff(first, second, block=HALF_BLOCK, n_boot=N_BOOT, seed=SEED)
        loyo = {f"mean_ic_ex_{y}": float(ic.loc[ic.index.year != y, s].mean()) for y in YEARS}
        drop = {y: ic[s].mean() - v for y, v in zip(YEARS, loyo.values())}
        top = max(drop, key=lambda y: drop[y])
        rows.append({"signal": s, "mean_2016_2019": float(first.mean()), "days_2016_2019": len(first),
                     "mean_2020_2023": float(second.mean()), "days_2020_2023": len(second),
                     "diff": est, "diff_ci_low": lo, "diff_ci_high": hi, "block": HALF_BLOCK,
                     "mean_ic_all": float(ic[s].mean()), "year_whose_removal_lowers_mean_most": top,
                     "mean_ic_without_that_year": loyo[f"mean_ic_ex_{top}"], **loyo})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. portfolios by year
def load_periods() -> pd.DataFrame:
    per = pd.read_csv(repo_path("results/portfolios/period_returns.csv"), parse_dates=["date", "exit_date"])
    per = per[(per.variant == "all_universe") & (per.offset == 0)].copy()
    for s, g in per.groupby("signal"):
        if len(g) != 98:
            raise ValueError(f"{s}: {len(g)} periods, expected 98")
    # reconstruct and check the stored net series
    tmu = per.top_gross - per.top_cost_base - per.bench
    ls = per.top_gross - per.bot_gross - per.top_cost_base - per.bot_cost_base
    assert np.allclose(tmu, per.top_excess_net_base, atol=2e-6), "top_minus_universe mismatch"
    assert np.allclose(ls, per.long_short_net_base, atol=2e-6), "long_short mismatch"
    per["top_minus_universe"] = per.top_excess_net_base
    per["long_only_top"] = per.top_gross - per.top_cost_base
    per["long_short"] = per.long_short_net_base
    print(f"period returns: {per.groupby('signal').size().to_dict()} periods (offset 0, all_universe), "
          f"{per.date.min().date()}..{per.date.max().date()}, last exit {per.exit_date.max().date()}; "
          f"NaN in net series: {int(per[PORTFOLIO_TYPES].isna().sum().sum())}")
    return per


def portfolio_by_year(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SIGNALS:
        g = per[per.signal == s].sort_values("date")
        for y, v in by_year(g.top_minus_universe, g.date, YEARS).items():
            rows.append({"signal": s, "year": y, "periods": len(v), "net_base_excess_sum": float(v.sum()),
                         "net_base_excess_mean": float(v.mean()), "net_base_excess_sharpe_ann": sharpe_stat(v),
                         "hit_rate": float((v > 0).mean())})
    out = pd.DataFrame(rows)
    ref = pd.read_csv(repo_path("results/portfolios/by_year.csv"))
    ref = ref[ref.variant == "all_universe"].set_index(["signal", "year"]).top_excess_net_base_sum
    chk = out.set_index(["signal", "year"]).net_base_excess_sum
    diff = float((chk - ref.reindex(chk.index)).abs().max())
    print(f"per-year net excess sums vs results/portfolios/by_year.csv: max abs diff {diff:.2e}")
    assert diff < 1e-5
    return out


def counts(icy: pd.DataFrame, py: pd.DataFrame, stab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SIGNALS:
        a = icy[(icy.signal == s) & (icy.year != "all")]
        p = py[py.signal == s]
        total = p.net_base_excess_sum.sum()
        best = p.loc[p.net_base_excess_sum.idxmax()]
        rows.append({"signal": s, "years_ic_positive": int((a.mean_ic > 0).sum()),
                     "years_ic_ci_above_0": int((a.ci_low > 0).sum()),
                     "years_net_excess_positive": int((p.net_base_excess_sum > 0).sum()), "years": len(a),
                     "net_excess_total_sum": total, "best_year": int(best.year),
                     "best_year_net_excess": best.net_base_excess_sum,
                     "net_excess_total_without_best_year": total - best.net_base_excess_sum,
                     "net_excess_2018_2019": float(p[p.year.isin([2018, 2019])].net_base_excess_sum.sum()),
                     "ic_year_driver": stab.set_index("signal").loc[s, "year_whose_removal_lowers_mean_most"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. trial accounting
PORTFOLIO_INDEP = ("__top_minus_universe", "__long_only_top", "__long_short", "__top_minus_universe_highliq")
DUP_DIAG = {"diag_mom_12_1": "momentum", "diag_rev_1m": "reversal", "diag_vol_60": "low_vol",
            "diag_illiq_60": "illiquidity"}


def classify(row) -> tuple[str, str, bool]:
    """(class, reason, is_new_feature_diagnostic)."""
    inv, name, h = row.investigation, row["name"], int(row.horizon)
    if "placebo" in name:
        return "DEPENDENT", "placebo (shuffled labels/scores); never a candidate", False
    if inv == "2_baselines":
        if name in DUP_DIAG:
            return "DEPENDENT", f"duplicate of pre-specified baseline '{DUP_DIAG[name]}' (same feature, sign flip or identical)", False
        if name.startswith("diag_"):
            return "INDEPENDENT", "distinct single-feature signal x horizon whose dev IC was seen; could have been picked", True
        if name in ("momentum", "blend") and h == 20:
            return "DEPENDENT", "same signal/horizon later built into portfolios; counted via the 5_portfolios rows", False
        return "INDEPENDENT", "pre-specified baseline signal x horizon", False
    if inv == "1_3_models":
        if h == 20:
            return "DEPENDENT", "same scores later built into portfolios; counted via the 5_portfolios rows", False
        return "INDEPENDENT", "distinct model x horizon (walk-forward OOS)", False
    if inv == "2_4_incremental":
        if name.startswith("resid_") and "blend" in name:
            return "DEPENDENT", "positive control (blend residual) / diagnostic", False
        if name.startswith("resid_"):
            return "DEPENDENT", "residual IC: re-evaluation of already-logged scores against controls", False
        if name.startswith("diff_"):
            return "DEPENDENT", "IC difference score minus blend: comparison of already-logged scores", False
        if name.startswith("liq_"):
            return "DEPENDENT", "re-evaluation of an already-logged signal on a liquidity subset", False
        if name.startswith("hz_"):
            return "DEPENDENT", "re-evaluation of a logged 2_baselines trial on test years only", False
        if name.startswith("decay_"):
            return "DEPENDENT", "20d score evaluated at another horizon (decay diagnostic)", False
        raise ValueError(f"unclassified row {name}")
    if inv == "5_portfolios":
        if name.endswith(PORTFOLIO_INDEP):
            return "INDEPENDENT", "distinct signal x portfolio construction (4 signals x 4 types)", False
        if "_terminal_" in name:
            return "DEPENDENT", "stress re-run of the headline config (terminal-value rule)", False
        if name.endswith("_tiebreak_seeds"):
            return "DEPENDENT", "tie-break robustness re-run of the headline config", False
        if name.endswith("_offsets"):
            return "DEPENDENT", "start-offset robustness re-run of the headline config", False
        raise ValueError(f"unclassified row {name}")
    if inv == INVESTIGATION:
        return "DEPENDENT", "investigation 6 re-evaluation of existing scores/returns", False
    if inv == "7_robustness":
        if name in ("lgbm_20_val252", "lgbm_20_fixed22"):
            return "INDEPENDENT", "new model configuration (validation block / stopping rule)", False
        return "DEPENDENT", "difference or subset re-evaluation of already-logged scores/returns", False
    raise ValueError(f"unknown investigation {inv}")


def trial_accounting() -> tuple[pd.DataFrame, dict]:
    log = pd.read_csv(repo_path(LOG))
    cls = log.apply(classify, axis=1, result_type="expand")
    out = pd.DataFrame({"row_index": log.index, "investigation": log.investigation, "name": log["name"],
                        "horizon": log.horizon, "class": cls[0], "reason": cls[1],
                        "new_feature_diagnostic": cls[2]})
    # conservative: every row that reports an IC or a Sharpe as a candidate, i.e. all rows except
    # placebos and investigation-6 re-evaluations
    out["in_conservative"] = ~out.name.str.contains("placebo") & (out.investigation != INVESTIGATION)
    n = {"rows": len(out),
         "N_independent": int((out["class"] == "INDEPENDENT").sum()),
         "N_independent_excl_new_feature_diag": int(((out["class"] == "INDEPENDENT") & ~out.new_feature_diagnostic).sum()),
         "N_conservative": int(out.in_conservative.sum())}
    print("trial classification by investigation:\n",
          out.groupby(["investigation", "class"]).size().unstack(fill_value=0).to_string())
    print(f"N: {n}")
    return out, n


# ---------------------------------------------------------------- 4. DSR
def independent_sharpes(per_all: pd.DataFrame, log: pd.DataFrame, cls: pd.DataFrame) -> pd.DataFrame:
    """Annualised net-base Sharpe of the 16 independent portfolio trials, recomputed from
    period_returns and compared with the logged value."""
    rows = []
    hl = per_all[(per_all.variant == "high_liquidity") & (per_all.offset == 0)]
    al = per_all[(per_all.variant == "all_universe") & (per_all.offset == 0)]
    for i in cls[(cls["class"] == "INDEPENDENT") & (cls.investigation == "5_portfolios")].row_index:
        name = log.loc[i, "name"]
        sig, pf = name.split("__")
        if pf == "top_minus_universe_highliq":
            x = hl[hl.signal == sig].top_excess_net_base
        else:
            g = al[al.signal == sig]
            x = {"top_minus_universe": g.top_excess_net_base, "long_only_top": g.top_gross - g.top_cost_base,
                 "long_short": g.long_short_net_base}[pf]
        sr = sharpe_stat(x)
        rows.append({"row_index": i, "name": name, "periods": len(x), "sharpe_ann": sr,
                     "logged_sharpe_ann": log.loc[i, "sharpe_net"], "sharpe_per_period": sr / np.sqrt(PERIODS_PER_YEAR)})
    out = pd.DataFrame(rows)
    d = float((out.sharpe_ann - out.logged_sharpe_ann).abs().max())
    print(f"16 independent portfolio Sharpes recomputed vs trial log: max abs diff {d:.2e} "
          f"(period_returns.csv is stored to 6 decimals)")
    assert d < 1e-4
    return out


def dsr_table(per: pd.DataFrame, srs: pd.DataFrame, n: dict) -> tuple[pd.DataFrame, dict]:
    var_all = float(srs.sharpe_per_period.var(ddof=1))
    excess = srs[~srs.name.str.endswith("__long_only_top")]
    var_excess = float(excess.sharpe_per_period.var(ddof=1))
    vars_ = {"V_all16": var_all, "V_excess12": var_excess}
    print(f"cross-trial variance of per-period Sharpe (ddof=1): all 16 = {var_all:.6f} "
          f"(annualised {var_all * PERIODS_PER_YEAR:.4f}); 12 excluding long-only absolute = {var_excess:.6f} "
          f"(annualised {var_excess * PERIODS_PER_YEAR:.4f})")
    targets = [("lgbm_20", "top_minus_universe"), ("ridge_20", "top_minus_universe"),
               ("momentum", "top_minus_universe"), ("lgbm_20", "long_only_top"), ("lgbm_20", "long_short")]
    ns = {"N_independent": n["N_independent"], "N_conservative": n["N_conservative"],
          "N_independent_excl_new_feature_diag": n["N_independent_excl_new_feature_diag"]}
    rows = []
    for sig, pf in targets:
        x = per[per.signal == sig].sort_values("date")[pf].to_numpy()
        for vname, v in vars_.items():
            for nname, nn in ns.items():
                d = deflated_sharpe(x, nn, v)
                rows.append({"strategy": f"{sig}__{pf}", "V_choice": vname, "N_choice": nname, **d,
                             "sr_ann": d["sr"] * np.sqrt(PERIODS_PER_YEAR),
                             "sr0_ann": d["sr0"] * np.sqrt(PERIODS_PER_YEAR)})
    return pd.DataFrame(rows), vars_


# ---------------------------------------------------------------- validation
def spot_check_ic(ic: pd.DataFrame) -> dict:
    """Recompute lgbm_20's 2019 daily IC from scores_dev + panel_dev with scipy.spearmanr."""
    scores = pd.read_parquet(interim() / "scores_dev.parquet", columns=["date", "stock_id", "score_lgbm_20"])
    scores = scores[scores.date.dt.year == 2019]
    panel = load_research_panel("dev")[["date", "stock_id", "fwd_20"]]
    panel = panel[panel.date.dt.year == 2019]
    d = scores.merge(panel, on=["date", "stock_id"], how="left", validate="1:1")
    n_nan = int(d.fwd_20.isna().sum())
    d = d.dropna(subset=["fwd_20", "score_lgbm_20"])
    print(f"spot check 2019: {len(scores)} score rows, {n_nan} without fwd_20 (purged/missing) excluded")
    per_day = {}
    for dt_, g in d.groupby("date"):
        if len(g) >= 100:
            per_day[dt_] = stats.spearmanr(g.score_lgbm_20, g.fwd_20).statistic
    mine = pd.Series(per_day)
    ref = ic.loc[ic.index.year == 2019, "lgbm_20"]
    common = mine.index.intersection(ref.index)
    return {"days_recomputed": len(mine), "days_pipeline": len(ref), "days_common": len(common),
            "mean_recomputed": float(mine.mean()), "mean_pipeline": float(ref.mean()),
            "max_abs_daily_diff": float((mine[common] - ref[common]).abs().max()),
            "rows_without_label": n_nan}


def spot_check_dsr(per: pd.DataFrame, n_trials: int, var_sr: float) -> dict:
    """DSR inputs for lgbm top-minus-universe recomputed with plain numpy, no helper functions."""
    x = per[per.signal == "lgbm_20"].sort_values("date").top_minus_universe.to_numpy()
    T = len(x)
    mu = x.sum() / T
    sd = np.sqrt(((x - mu) ** 2).sum() / T)
    sr = mu / sd
    g3 = (((x - mu) / sd) ** 3).sum() / T
    g4 = (((x - mu) / sd) ** 4).sum() / T
    z = ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n_trials)
         + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    sr0 = np.sqrt(var_sr) * z
    den = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    zd = (sr - sr0) * np.sqrt(T - 1) / den
    z0 = sr * np.sqrt(T - 1) / den
    return {"T": T, "mean": mu, "std": sd, "sr": sr, "sr_ann": sr * np.sqrt(PERIODS_PER_YEAR), "skew": g3,
            "kurt": g4, "N": n_trials, "Z": z, "var_sr": var_sr, "sr0": sr0, "denominator": den,
            "z_dsr": zd, "dsr": stats.norm.cdf(zd), "z_psr0": z0, "psr_0": stats.norm.cdf(z0),
            "check_vs_module": float(abs(stats.norm.cdf(zd) - deflated_sharpe(x, n_trials, var_sr)["dsr"]))}


def universe_check() -> dict:
    s = pd.read_parquet(interim() / "scores_dev.parquet", columns=["date", "stock_id"])
    u = s[s.stock_id == "UNITECH"]
    return {"UNITECH_rows": len(u), "UNITECH_last_score": str(u.date.max().date()),
            "UNITECH_rows_after_2018-09-28": int((u.date > pd.Timestamp("2018-09-28")).sum())}


def leakage_check(ic: pd.DataFrame, per: pd.DataFrame) -> dict:
    panel_dates = pd.DatetimeIndex(sorted(load_research_panel("dev").date.unique()))
    last_ic = ic.index.max()
    pos = panel_dates.get_loc(last_ic)
    exit_pos = pos + 1 + 20
    last_label_exit = panel_dates[exit_pos] if exit_pos < len(panel_dates) else None
    return {"last_ic_date": str(last_ic.date()),
            "last_ic_label_exit": str(last_label_exit.date()) if last_label_exit is not None else "beyond panel",
            "last_period_exit": str(per.exit_date.max().date()), "dev_end": str(END.date()),
            "last_panel_date": str(panel_dates.max().date())}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--force-log", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)

    ic = load_ic()
    icy = ic_by_year(ic)
    stab = ic_stability(ic)
    per = load_periods()
    py = portfolio_by_year(per)
    cnt = counts(icy, py, stab)
    icy.to_csv(OUT / "ic_by_year.csv", index=False, float_format="%.6f")
    stab.to_csv(OUT / "ic_half_split.csv", index=False, float_format="%.6f")
    py.to_csv(OUT / "portfolio_by_year.csv", index=False, float_format="%.6f")
    cnt.to_csv(OUT / "year_counts.csv", index=False, float_format="%.6f")
    print("\nIC by year (block", YEAR_BLOCK, ")\n", icy.to_string(index=False))
    print("\nhalf split\n", stab.iloc[:, :13].to_string(index=False))
    print("\nportfolio by year\n", py.to_string(index=False))
    print("\ncounts\n", cnt.to_string(index=False))

    log_before = pd.read_csv(repo_path(LOG))
    cls, n = trial_accounting()
    cls.to_csv(OUT / "trial_classification.csv", index=False)
    per_all = pd.read_csv(repo_path("results/portfolios/period_returns.csv"))
    srs = independent_sharpes(per_all, log_before, cls)
    srs.to_csv(OUT / "independent_sharpes.csv", index=False, float_format="%.6f")
    print(srs.to_string(index=False))
    dsr, vars_ = dsr_table(per, srs, n)
    dsr.to_csv(OUT / "dsr.csv", index=False, float_format="%.6f")
    print("\nDSR\n", dsr.to_string(index=False))

    print("\nvalidation")
    v_ic = spot_check_ic(ic)
    print("spot check IC 2019 lgbm_20:", v_ic)
    v_dsr = spot_check_dsr(per, n["N_independent"], vars_["V_all16"])
    print("hand DSR inputs, lgbm top-minus-universe:", {k: round(float(v), 6) for k, v in v_dsr.items()})
    print("universe:", universe_check())
    print("leakage:", leakage_check(ic, per))

    if args.no_log:
        return
    if (log_before.investigation == INVESTIGATION).any() and not args.force_log:
        print(f"trial log already has {INVESTIGATION} rows; nothing appended (use --force-log)")
        return
    note = "re-evaluation of already-logged scores/returns (DEPENDENT); not a new trial, do not count in N"
    for s in SIGNALS:
        r = stab.set_index("signal").loc[s]
        log_trial(INVESTIGATION, f"{s}__ic_by_year", {"block_year": YEAR_BLOCK, "block_half": HALF_BLOCK,
                                                     "years": "2016-2023", "label": "fwd_20"}, 20,
                  mean_ic=float(r.mean_ic_all), notes=f"{note}; 2016-19 minus 2020-23 = {r['diff']:.4f} "
                  f"[{r.diff_ci_low:.4f}, {r.diff_ci_high:.4f}]")
    main_rows = dsr[(dsr.V_choice == "V_all16") & (dsr.N_choice == "N_independent")]
    for _, r in main_rows.iterrows():
        log_trial(INVESTIGATION, f"{r.strategy}__dsr", {"N": int(r.N), "V_choice": "V_all16", "offset": 0,
                                                       "costs": "base", "periods": int(r["T"])}, 20,
                  sharpe_net=float(r.sr_ann), notes=f"{note}; DSR {r.dsr:.4f}, PSR(0) {r.psr_0:.4f}, "
                  f"SR0_ann {r.sr0_ann:.4f}")
    print(f"logged {len(SIGNALS) + len(main_rows)} dependent rows under {INVESTIGATION}")


if __name__ == "__main__":
    main()
