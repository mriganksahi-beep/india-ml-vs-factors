"""Investigation 5 (tradability): decile portfolios, turnover, Indian costs, break-even cost.

Development period only (signal dates 2016-01-01..2023-12-29, the out-of-sample years of
the walk-forward scores). The holdout is never loaded.

Signals (higher = expected higher return):
  lgbm_20  = score_lgbm_20 (out of sample, scores_dev.parquet)
  ridge_20 = score_ridge_20 (out of sample)
  blend    = pre-specified baseline blend (imvf.research.portfolios.blend_signal),
             checked against scripts/run_baselines.build_signals on two dates
  momentum = mom_12_1

Design (pre-specified): rebalance every 20th session from the first 2016 session (offset 0;
all 20 offsets as robustness); deciles of the day's universe by the signal; equal weight;
period return per name = fwd_20 (entry close t+1, exit close t+21). See
imvf.research.portfolios for turnover and cost conventions.

Benchmark ("universe"): equal weight of ALL universe rows on the rebalance date (every
point-in-time member with a label), whatever the signal; it is charged no cost.

Outputs: results/portfolios/*.csv. Trial log: one row per signal x variant; if rows for
investigation "5_portfolios" exist, nothing is appended (use --force-log deliberately).

Run:
  export IMVF_DATA_ROOT=...; PYTHONPATH=src python3 scripts/run_portfolios.py [--no-log]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from imvf.config import load_config, repo_path
from imvf.research.costs import SCENARIOS, cost_per_side
from imvf.research.metrics import block_bootstrap_ci
from imvf.research.panel import load_research_panel
from imvf.research.portfolios import (HORIZON, N_DECILES, PERIODS_PER_YEAR, STEP, BucketLookup,
                                      assign_deciles, blend_signal, break_even, performance,
                                      rebalance_dates, sharpe_stat, simulate_book)
from imvf.research.trials import LOG, log_trial

INVESTIGATION = "5_portfolios"
START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2023-12-29")
SIGNALS = {"lgbm_20": "score_lgbm_20", "ridge_20": "score_ridge_20", "blend": "blend", "momentum": "mom_12_1"}
BOOT_BLOCK = 6
SC = list(SCENARIOS)
OUT = repo_path("results/portfolios")
SPOT_SIGNAL, SPOT_PERIOD = "lgbm_20", 30


def interim():
    return repo_path(load_config()["paths"]["interim"])


# ---------------------------------------------------------------- data
def load_data():
    cols = ["date", "stock_id", "mom_12_1", "rev_1m", "vol_60", "illiq_60", "fwd_20",
            "exit_after_last_trade_20", "entry_after_last_trade", "liq_bucket"]
    panel = load_research_panel("dev")[cols]                  # dev only; holdout sealed
    panel = panel.sort_values(["date", "stock_id"]).reset_index(drop=True)
    panel["blend"] = blend_signal(panel)                      # daily cross-sections over the full dev panel
    sessions = pd.DatetimeIndex(sorted(panel["date"].unique()))
    scores = pd.read_parquet(interim() / "research" / "scores_dev.parquet",
                             columns=["date", "stock_id", "test_year", "score_lgbm_20", "score_ridge_20"])
    bad = (scores["test_year"] != scores["date"].dt.year).sum()
    assert bad == 0, f"{bad} score rows are not out of sample (test_year != year)"
    win = panel[(panel["date"] >= START) & (panel["date"] <= END)]
    df = win.merge(scores, on=["date", "stock_id"], how="left", validate="1:1", indicator=True)
    n_miss = int((df["_merge"] != "both").sum())
    print(f"panel rows in {START.date()}..{END.date()}: {len(win):,}; rows without an ML score: {n_miss}")
    assert n_miss == 0
    df = df.drop(columns="_merge").sort_values(["date", "stock_id"]).reset_index(drop=True)
    return panel, df, sessions


def verify_blend(panel: pd.DataFrame) -> list[str]:
    """Compare our blend to scripts/run_baselines.build_signals on two dates."""
    spec = importlib.util.spec_from_file_location("run_baselines", repo_path("scripts/run_baselines.py"))
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    lines = []
    for d in (pd.Timestamp("2017-06-15"), pd.Timestamp("2021-11-10")):
        full = load_research_panel("dev")
        day_full = full[full["date"] == d].reset_index(drop=True)
        ref = rb.build_signals(day_full).set_index("stock_id")["blend"]
        ours = panel[panel["date"] == d].set_index("stock_id")["blend"]
        j = pd.concat([ref.rename("ref"), ours.rename("ours")], axis=1)
        diff = float((j["ref"] - j["ours"]).abs().max())
        nan_mismatch = int((j["ref"].isna() != j["ours"].isna()).sum())
        lines.append(f"{d.date()}: {len(j)} names, max |diff| = {diff:.2e}, NaN mismatches = {nan_mismatch}")
        assert diff < 1e-12 and nan_mismatch == 0
    return lines


# ---------------------------------------------------------------- one variant
def run_variant(df, sessions, signal, offset, bucket_at, universe="all", fwd="fwd_20",
                sim_deciles=(1, N_DECILES), tiebreak_seed=None):
    """Period table for one signal x offset x universe; simulated books for ``sim_deciles``.

    Ties in the signal are broken by row order: rows are sorted by stock_id (default, deterministic)
    or, with ``tiebreak_seed``, shuffled within the day by a seeded permutation (sensitivity)."""
    rng = np.random.default_rng(tiebreak_seed) if tiebreak_seed is not None else None
    pos = pd.Series(np.arange(len(sessions)), index=sessions)
    dates = rebalance_dates(sessions, START, END, offset)
    by_date = dict(tuple(df.groupby("date", sort=True)))
    rows, books, dropped = [], {d: [] for d in sim_deciles}, []
    for t in dates:
        day = by_date[t]
        if universe == "high":
            day = day[day["liq_bucket"] == "high"]
        if day[fwd].isna().all():
            dropped.append(t)
            continue
        if day[fwd].isna().any():
            raise ValueError(f"{t.date()}: some but not all universe labels missing")
        if dropped:
            raise ValueError(f"valid period {t.date()} after a dropped one: gap in the chain")
        if rng is not None:
            day = day.iloc[rng.permutation(len(day))]
        k = pos[t]
        trade, exit_ = sessions[k + 1], sessions[k + 1 + HORIZON]
        dec = assign_deciles(day[signal])
        r = day[fwd].to_numpy()
        row = {"date": t, "trade_date": trade, "exit_date": exit_, "n_universe": len(day),
               "n_signal_nan": int(dec.isna().sum()), "bench": float(r.mean())}
        for q in range(1, N_DECILES + 1):
            m = (dec == q).to_numpy()
            row[f"n_d{q}"] = int(m.sum())
            row[f"d{q}"] = float(r[m].mean())
        rows.append(row)
        for q in sim_deciles:
            m = (dec == q).to_numpy()
            books[q].append({"date": t, "trade_date": trade,
                             "returns": pd.Series(r[m], index=day["stock_id"].to_numpy()[m])})
    per = pd.DataFrame(rows)
    # contiguity: exit of period k is the entry of period k+1
    assert (per["exit_date"].iloc[:-1].to_numpy() == per["trade_date"].iloc[1:].to_numpy()).all()
    sims = {q: simulate_book(books[q], bucket_at) for q in sim_deciles}
    for q, s in sims.items():
        assert np.allclose(s["gross"].to_numpy(), per[f"d{q}"].to_numpy())   # sim == simple decile mean
        tag = "top" if q == N_DECILES else "bot" if q == 1 else f"d{q}"
        per[f"{tag}_turnover"] = s["turnover"].to_numpy()
        for sc in SC:
            per[f"{tag}_cost_{sc}"] = s[f"cost_{sc}"].to_numpy()
    per["top_gross"], per["bot_gross"] = per[f"d{N_DECILES}"], per["d1"]
    return per, books, dropped


def series(per, portfolio, sc):
    """Period-return series of a portfolio under a scenario ('gross' or a cost scenario)."""
    top_c = 0.0 if sc == "gross" else per[f"top_cost_{sc}"]
    bot_c = 0.0 if sc == "gross" else per[f"bot_cost_{sc}"]
    if portfolio == "universe":
        return per["bench"]
    if portfolio == "long_only_top":
        return per["top_gross"] - top_c
    if portfolio == "top_minus_universe":
        return per["top_gross"] - top_c - per["bench"]
    if portfolio == "long_short":
        return per["top_gross"] - per["bot_gross"] - top_c - bot_c
    raise KeyError(portfolio)


def summary_rows(per, signal, extra=None, portfolios=("universe", "long_only_top", "top_minus_universe",
                                                       "long_short"), ci=True):
    out = []
    for pf in portfolios:
        legs = ["top", "bot"] if pf == "long_short" else ["top"] if pf != "universe" else []
        base_cost = sum(per[f"{l}_cost_base"] for l in legs) if legs else None
        traded = sum(2 * per[f"{l}_turnover"] for l in legs) if legs else None
        gross_mean = float(series(per, pf, "gross").mean())
        for sc in ["gross"] + SC:
            if pf == "universe" and sc != "gross":
                continue
            x = series(per, pf, sc).to_numpy()
            row = {"signal": signal, "portfolio": pf, "scenario": sc, **(extra or {}), **performance(x)}
            if ci:
                _, row["mean_ci_low"], row["mean_ci_high"] = block_bootstrap_ci(x, block=BOOT_BLOCK)
                _, row["sharpe_ci_low"], row["sharpe_ci_high"] = block_bootstrap_ci(x, stat=sharpe_stat,
                                                                                    block=BOOT_BLOCK)
            if legs:
                row["turnover_top"] = float(per["top_turnover"].mean())
                row["turnover_top_ex_first"] = float(per["top_turnover"].iloc[1:].mean())
                if "bot" in legs:
                    row["turnover_bot"] = float(per["bot_turnover"].mean())
                row["mean_cost"] = 0.0 if sc == "gross" else float(sum(per[f"{l}_cost_{sc}"] for l in legs).mean())
                row.update(break_even(gross_mean, float(base_cost.mean()), float(traded.mean())))
            out.append(row)
    return out


# ---------------------------------------------------------------- main
def main(force_log: bool, no_log: bool):
    OUT.mkdir(parents=True, exist_ok=True)
    for b in ("low", "mid", "high"):         # break-even multiple assumes costs scale linearly
        for sc, mult in SCENARIOS.items():
            assert abs(cost_per_side(b, sc) - mult * cost_per_side(b, "base")) < 1e-15
    panel, df, sessions = load_data()
    print("blend vs run_baselines.build_signals:", *verify_blend(panel), sep="\n  ")
    for name, col in SIGNALS.items():
        df[name] = df[col]
    cov = {s: float(df[s].notna().mean()) for s in SIGNALS}
    print("signal coverage on universe rows 2016-2023:", {k: round(v, 5) for k, v in cov.items()})
    bucket_at = BucketLookup.from_panel(panel)
    trials = []

    # ---- headline: offset 0, full universe, all deciles simulated (decile table)
    head, head_books, perf_rows, dec_rows, per_rows, year_rows = {}, {}, [], [], [], []
    for s in SIGNALS:
        per, books, dropped = run_variant(df, sessions, s, 0, bucket_at, sim_deciles=tuple(range(1, N_DECILES + 1)))
        head[s] = per
        head_books[s] = books
        print(f"\n{s}: {len(per)} periods {per['date'].min().date()}..{per['date'].max().date()}, "
              f"dropped {[d.date().isoformat() for d in dropped]} (fwd_20 purged at dev end)")
        for q in range(1, N_DECILES + 1):
            tag = "top" if q == N_DECILES else "bot" if q == 1 else f"d{q}"
            x = per[f"d{q}"]
            dec_rows.append({"signal": s, "decile": q, "n_periods": len(per), "mean_names": per[f"n_d{q}"].mean(),
                             "mean_ret_20d": x.mean(), "ann_return": x.mean() * PERIODS_PER_YEAR,
                             "sharpe_gross": sharpe_stat(x), "hit_rate": (x > 0).mean(),
                             "mean_excess_vs_universe": (x - per["bench"]).mean(),
                             "mean_turnover": per[f"{tag}_turnover"].mean(),
                             "mean_cost_base": per[f"{tag}_cost_base"].mean(),
                             "mean_net_base": (x - per[f"{tag}_cost_base"]).mean()})
        dec_rows.append({"signal": s, "decile": "universe", "n_periods": len(per),
                         "mean_names": per["n_universe"].mean(), "mean_ret_20d": per["bench"].mean(),
                         "ann_return": per["bench"].mean() * PERIODS_PER_YEAR, "sharpe_gross": sharpe_stat(per["bench"]),
                         "hit_rate": (per["bench"] > 0).mean()})
        perf_rows += summary_rows(per, s)
        out = per.copy()
        out.insert(0, "signal", s)
        out.insert(1, "variant", "all_universe")
        out.insert(2, "offset", 0)
        for sc in SC:
            out[f"top_excess_net_{sc}"] = series(per, "top_minus_universe", sc)
            out[f"long_short_net_{sc}"] = series(per, "long_short", sc)
        per_rows.append(out)
        for y, g in per.groupby(per["date"].dt.year):
            r = {"signal": s, "year": y, "variant": "all_universe", "n_periods": len(g), "universe_sum": g["bench"].sum(),
                 "top_excess_gross_sum": series(g, "top_minus_universe", "gross").sum()}
            for sc in SC:
                r[f"top_excess_net_{sc}_sum"] = series(g, "top_minus_universe", sc).sum()
            r["top_excess_net_base_ann"] = series(g, "top_minus_universe", "base").mean() * PERIODS_PER_YEAR
            r["long_short_net_base_sum"] = series(g, "long_short", "base").sum()
            r["top_turnover_mean"] = g["top_turnover"].mean()
            year_rows.append(r)
    perf = pd.DataFrame(perf_rows)
    pd.DataFrame(dec_rows).to_csv(OUT / "decile_returns.csv", index=False, float_format="%.6f")
    print("bucket lookups so far:", bucket_at.counts)

    # ---- high-liquidity tercile only
    hl_rows = []
    for s in SIGNALS:
        per, _, _ = run_variant(df, sessions, s, 0, bucket_at, universe="high")
        allu = head[s].set_index("date")["bench"].reindex(per["date"]).to_numpy()
        assert not np.isnan(allu).any()
        rows = summary_rows(per, s, extra={"benchmark": "high_tercile_ew"})
        for sc in ["gross"] + SC:          # same top decile against the full-universe benchmark
            x = (per["top_gross"] - (0 if sc == "gross" else per[f"top_cost_{sc}"]) - allu).to_numpy()
            r = {"signal": s, "portfolio": "top_minus_universe", "scenario": sc, "benchmark": "full_universe_ew",
                 **performance(x)}
            _, r["mean_ci_low"], r["mean_ci_high"] = block_bootstrap_ci(x, block=BOOT_BLOCK)
            _, r["sharpe_ci_low"], r["sharpe_ci_high"] = block_bootstrap_ci(x, stat=sharpe_stat, block=BOOT_BLOCK)
            r["turnover_top"] = per["top_turnover"].mean()
            rows.append(r)
        for r in rows:
            r["mean_names_top"] = per["n_d10"].mean()
            r["mean_names_universe"] = per["n_universe"].mean()
        hl_rows += rows
        out = per.copy()
        out.insert(0, "signal", s)
        out.insert(1, "variant", "high_liquidity")
        out.insert(2, "offset", 0)
        for sc in SC:
            out[f"top_excess_net_{sc}"] = series(per, "top_minus_universe", sc)
            out[f"long_short_net_{sc}"] = series(per, "long_short", sc)
        per_rows.append(out)
        hb = [r for r in rows if r["portfolio"] == "top_minus_universe" and r["scenario"] == "base"
              and r["benchmark"] == "high_tercile_ew"][0]
        trials.append((s, "top_minus_universe_highliq", hb, "high-liquidity tercile only; benchmark EW high tercile"))
        for y, g in per.groupby(per["date"].dt.year):
            year_rows.append({"signal": s, "year": y, "variant": "high_liquidity", "n_periods": len(g),
                              "top_excess_net_base_sum": series(g, "top_minus_universe", "base").sum()})
    hl = pd.DataFrame(hl_rows)
    hl.to_csv(OUT / "high_liquidity.csv", index=False, float_format="%.6f")
    yr = pd.DataFrame(year_rows)
    yr.to_csv(OUT / "by_year.csv", index=False, float_format="%.6f")

    # ---- all 20 start offsets (point estimates only)
    off_rows = []
    for s in SIGNALS:
        for o in range(STEP):
            per = head[s] if o == 0 else run_variant(df, sessions, s, o, bucket_at)[0]
            te = series(per, "top_minus_universe", "base")
            ls = series(per, "long_short", "base")
            off_rows.append({"signal": s, "offset": o, "first_date": per["date"].min().date(),
                             "n_periods": len(per),
                             "top_excess_gross_ann": series(per, "top_minus_universe", "gross").mean() * PERIODS_PER_YEAR,
                             "top_excess_net_base_ann": te.mean() * PERIODS_PER_YEAR,
                             "top_excess_net_base_sharpe": sharpe_stat(te),
                             "long_only_top_net_base_ann": series(per, "long_only_top", "base").mean() * PERIODS_PER_YEAR,
                             "long_short_gross_ann": series(per, "long_short", "gross").mean() * PERIODS_PER_YEAR,
                             "long_short_net_base_ann": ls.mean() * PERIODS_PER_YEAR,
                             "long_short_net_base_sharpe": sharpe_stat(ls),
                             "top_turnover": per["top_turnover"].mean()})
            if o > 0:
                out = per.copy()
                out.insert(0, "signal", s)
                out.insert(1, "variant", "all_universe")
                out.insert(2, "offset", o)
                for sc in SC:
                    out[f"top_excess_net_{sc}"] = series(per, "top_minus_universe", sc)
                    out[f"long_short_net_{sc}"] = series(per, "long_short", sc)
                per_rows.append(out)
    offs = pd.DataFrame(off_rows)
    offs.to_csv(OUT / "offsets.csv", index=False, float_format="%.6f")
    print("\noffset ranges (annualised, base costs):")
    print(offs.groupby("signal")[["top_excess_net_base_ann", "top_excess_net_base_sharpe",
                                  "long_short_net_base_ann", "long_short_net_base_sharpe"]].agg(["min", "median", "max"])
          .round(4).to_string())

    # ---- terminal-value sensitivity
    term_rows = []
    for pen in (None, -0.30, -1.00):
        d2 = df.copy()
        d2["fwd_pen"] = d2["fwd_20"]
        if pen is not None:
            d2.loc[d2["exit_after_last_trade_20"], "fwd_pen"] = pen
        for s in SIGNALS:
            per, books, _ = run_variant(d2, sessions, s, 0, bucket_at, fwd="fwd_pen")
            flag = d2.set_index(["date", "stock_id"])["exit_after_last_trade_20"]
            n_top = sum(int(flag.reindex(pd.MultiIndex.from_product([[b["date"]], b["returns"].index])).sum())
                        for b in books[N_DECILES])
            n_bot = sum(int(flag.reindex(pd.MultiIndex.from_product([[b["date"]], b["returns"].index])).sum())
                        for b in books[1])
            n_uni = int(d2[d2["date"].isin(per["date"])]["exit_after_last_trade_20"].sum())
            te = series(per, "top_minus_universe", "base")
            te_unpen_bench = per["top_gross"] - per["top_cost_base"] - head[s]["bench"].to_numpy()
            ls = series(per, "long_short", "base")
            est, lo, hi = block_bootstrap_ci(te.to_numpy(), block=BOOT_BLOCK)
            row = {"signal": s, "terminal_return": "label (cash rule)" if pen is None else pen,
                   "flagged_holdings_top": n_top, "flagged_holdings_bottom": n_bot,
                   "flagged_holdings_universe": n_uni,
                   "top_excess_net_base_ann": est * PERIODS_PER_YEAR, "ci_low_ann": lo * PERIODS_PER_YEAR,
                   "ci_high_ann": hi * PERIODS_PER_YEAR, "top_excess_net_base_sharpe": sharpe_stat(te),
                   "top_excess_net_base_ann_bench_unpenalised": te_unpen_bench.mean() * PERIODS_PER_YEAR,
                   "long_short_net_base_ann": ls.mean() * PERIODS_PER_YEAR,
                   "long_short_net_base_sharpe": sharpe_stat(ls)}
            term_rows.append(row)
            if pen is not None:
                trials.append((s, f"top_minus_universe_terminal_{pen}", {"sharpe": sharpe_stat(te)},
                               f"stress of the headline config: flagged labels set to {pen} (portfolio and benchmark)"))
    term = pd.DataFrame(term_rows)
    term.to_csv(OUT / "terminal_sensitivity.csv", index=False, float_format="%.6f")
    print("\nterminal sensitivity:\n", term.round(4).to_string(index=False))

    # ---- placebo: signal shuffled within each rebalance day (lgbm_20)
    rng = np.random.default_rng(20261207)
    d3 = df.copy()
    d3["placebo"] = d3.groupby("date")["lgbm_20"].transform(lambda x: rng.permutation(x.to_numpy()))
    pl = run_variant(d3, sessions, "placebo", 0, bucket_at)[0]
    pl_row = {}
    for pf in ("long_short", "top_minus_universe"):
        est, lo, hi = block_bootstrap_ci(series(pl, pf, "gross").to_numpy(), block=BOOT_BLOCK)
        pl_row[f"{pf}_gross_ann"], pl_row[f"{pf}_ci_low_ann"], pl_row[f"{pf}_ci_high_ann"] = \
            est * PERIODS_PER_YEAR, lo * PERIODS_PER_YEAR, hi * PERIODS_PER_YEAR
    pl_row["top_turnover"] = pl["top_turnover"].mean()
    print("\nplacebo (lgbm_20 shuffled within day):", {k: round(float(v), 4) for k, v in pl_row.items()})

    # ---- tie-break sensitivity (lgbm_20 scores are heavily tied in 2021 and 2016)
    tb_rows = []
    for s in ("lgbm_20", "ridge_20"):
        for seed in [None] + list(range(1, 11 if s == "lgbm_20" else 3)):   # ridge has ~no ties: 2 seeds suffice
            per = head[s] if seed is None else run_variant(df, sessions, s, 0, bucket_at, tiebreak_seed=seed)[0]
            te = series(per, "top_minus_universe", "base")
            ls = series(per, "long_short", "base")
            r = {"signal": s, "tiebreak": "stock_id order" if seed is None else f"random seed {seed}",
                 "top_excess_net_base_ann": te.mean() * PERIODS_PER_YEAR, "top_excess_net_base_sharpe": sharpe_stat(te),
                 "long_short_net_base_ann": ls.mean() * PERIODS_PER_YEAR, "long_short_net_base_sharpe": sharpe_stat(ls),
                 "top_turnover": per["top_turnover"].mean()}
            for y in (2016, 2021):
                g = per[per["date"].dt.year == y]
                r[f"top_excess_net_base_sum_{y}"] = series(g, "top_minus_universe", "base").sum()
            tb_rows.append(r)
    tb = pd.DataFrame(tb_rows)
    tb.to_csv(OUT / "tiebreak_sensitivity.csv", index=False, float_format="%.6f")
    print("\ntie-break sensitivity:\n", tb.round(4).to_string(index=False))
    trials.append(("lgbm_20", "top_minus_universe_tiebreak_seeds",
                   {"sharpe": float(tb[tb.signal == "lgbm_20"]["top_excess_net_base_sharpe"].median())},
                   "random tie-break, 10 seeds; median net base Sharpe logged; range "
                   f"{tb[tb.signal == 'lgbm_20']['top_excess_net_base_sharpe'].min():.3f}.."
                   f"{tb[tb.signal == 'lgbm_20']['top_excess_net_base_sharpe'].max():.3f}"))

    perf.to_csv(OUT / "performance_summary.csv", index=False, float_format="%.6f")
    pr = pd.concat(per_rows, ignore_index=True)
    pr.to_csv(OUT / "period_returns.csv", index=False, float_format="%.6f")
    print("\nbucket lookups (all runs):", bucket_at.counts)

    show = perf[perf["portfolio"] != "universe"][["signal", "portfolio", "scenario", "ann_return", "mean_ci_low",
                                                   "mean_ci_high", "sharpe", "sharpe_ci_low", "sharpe_ci_high",
                                                   "max_drawdown", "hit_rate", "turnover_top",
                                                   "breakeven_multiple_of_base", "breakeven_pct_per_side"]]
    print("\nperformance (ann_return = mean x 12.6; mean CI per period):\n", show.round(4).to_string(index=False))
    print("\nuniverse benchmark:\n", perf[perf["portfolio"] == "universe"][["signal", "ann_return", "ann_vol",
                                                                          "sharpe", "max_drawdown"]].round(4).to_string(index=False))
    print("\nhigh liquidity:\n", hl[hl["scenario"].isin(["gross", "base"])][
        ["signal", "portfolio", "scenario", "benchmark", "ann_return", "mean_ci_low", "mean_ci_high", "sharpe",
         "sharpe_ci_low", "sharpe_ci_high", "turnover_top", "breakeven_multiple_of_base", "mean_names_top"]]
          .round(4).to_string(index=False))

    # suspicion rule
    for _, r in perf.iterrows():
        if r["scenario"] == "gross":
            continue
        if r["portfolio"] == "long_short" and r["sharpe"] > 1.5:
            print(f"SUSPICION: {r['signal']} long_short {r['scenario']} net Sharpe {r['sharpe']:.2f} > 1.5")
        if r["portfolio"] == "top_minus_universe" and r["ann_return"] > 0.10:
            print(f"SUSPICION: {r['signal']} top excess {r['scenario']} net {r['ann_return']:.3f}/yr > 10%")

    for s in SIGNALS:
        for pf in ("top_minus_universe", "long_only_top", "long_short"):
            r = perf[(perf.signal == s) & (perf.portfolio == pf) & (perf.scenario == "base")].iloc[0].to_dict()
            trials.append((s, pf, r, "headline offset 0, full universe"))
        o = offs[offs.signal == s]
        trials.append((s, "top_minus_universe_offsets", {"sharpe": float(o["top_excess_net_base_sharpe"].median())},
                       f"all 20 start offsets; net base Sharpe range {o['top_excess_net_base_sharpe'].min():.3f}"
                       f"..{o['top_excess_net_base_sharpe'].max():.3f} (median logged)"))
    trials.append(("lgbm_20", "placebo_shuffled_long_short", {"sharpe": None},
                   f"placebo: lgbm_20 shuffled within day; LS gross ann {pl_row['long_short_gross_ann']:.4f}"))
    write_trials(trials, force_log, no_log)

    validate(df, panel, sessions, head, head_books)


def write_trials(trials, force_log, no_log):
    path = repo_path(LOG)
    already = path.exists() and (pd.read_csv(path)["investigation"] == INVESTIGATION).any()
    if no_log:
        print(f"\nTRIAL LOG: --no-log (dry run); {len(trials)} rows NOT appended")
        return
    if already and not force_log:
        print(f"\nTRIAL LOG: rows for {INVESTIGATION} already in {LOG}; NOT appending again")
        return
    for s, name, r, notes in trials:
        sh = r.get("sharpe")
        cfg = {"signal": s, "variant": name, "rebalance": "every 20 sessions from first 2016 session",
               "deciles": 10, "weights": "equal", "label": "fwd_20", "costs": "costs.cost_per_side base",
               "period": "2016-01-01..2023-12-29"}
        extra = ""
        if "mean" in r:
            extra = (f"; net base mean/period {r['mean']:.5f} [{r.get('mean_ci_low', np.nan):.5f}, "
                     f"{r.get('mean_ci_high', np.nan):.5f}]; Sharpe CI [{r.get('sharpe_ci_low', np.nan):.3f}, "
                     f"{r.get('sharpe_ci_high', np.nan):.3f}]")
        log_trial(INVESTIGATION, f"{s}__{name}", cfg, HORIZON, sharpe_net=None if sh is None else float(sh),
                  notes=notes + extra)
    print(f"\nTRIAL LOG: appended {len(trials)} rows to {LOG}")


# ---------------------------------------------------------------- validation (independent routes)
def validate(df, panel, sessions, head, head_books):
    print("\n================ VALIDATION ================")
    # (1) coverage
    print("\n[coverage] names per decile per period (offset 0, full universe)")
    for s, per in head.items():
        n = per[[f"n_d{q}" for q in range(1, N_DECILES + 1)]].to_numpy()
        print(f"  {s:9s} periods={len(per)} names/decile min={n.min()} median={np.median(n):.0f} max={n.max()}; "
              f"universe/period min={per['n_universe'].min()} max={per['n_universe'].max()}; "
              f"signal NaN per period: max {per['n_signal_nan'].max()}, total {per['n_signal_nan'].sum()}")

    # (2) spot-check one rebalance by hand from prices.parquet
    per = head[SPOT_SIGNAL]
    books = head_books[SPOT_SIGNAL]
    t, t_prev = per["date"].iloc[SPOT_PERIOD], per["date"].iloc[SPOT_PERIOD - 1]
    top = books[N_DECILES][SPOT_PERIOD]["returns"]
    prev = books[N_DECILES][SPOT_PERIOD - 1]["returns"]
    ids = sorted(set(top.index) | set(prev.index))
    px = pq.read_table(interim() / "prices.parquet", columns=["stock_id", "date", "adj_close"],
                       filters=[("stock_id", "in", ids)]).to_pandas()
    all_sessions = pd.DatetimeIndex(sorted(pq.read_table(interim() / "prices.parquet", columns=["date"])
                                           .column("date").to_pandas().unique()))
    wide = px.pivot(index="date", columns="stock_id", values="adj_close").astype("float64") \
        .reindex(all_sessions).ffill()

    def hand_fwd(sid, d):
        k = all_sessions.get_loc(d)
        return wide.loc[all_sessions[k + 21], sid] / wide.loc[all_sessions[k + 1], sid] - 1, \
            all_sessions[k + 1], all_sessions[k + 21]

    day = df[df["date"] == t].sort_values(SPOT_SIGNAL, ascending=False)
    print(f"\n[spot-check] {SPOT_SIGNAL}, period {SPOT_PERIOD}, rebalance {t.date()}: universe {len(day)}, "
          f"top decile {len(top)} names (highest scores):")
    hand = {}
    for sid in top.index:
        f, e1, e2 = hand_fwd(sid, t)
        hand[sid] = f
    print("  " + ", ".join(top.index[:len(top)]))
    hm = float(np.mean(list(hand.values())))
    print(f"  entry {e1.date()} exit {e2.date()}; hand EW mean fwd_20 = {hm:.10f}; pipeline top_gross = "
          f"{per['top_gross'].iloc[SPOT_PERIOD]:.10f}; diff {abs(hm - per['top_gross'].iloc[SPOT_PERIOD]):.2e}; "
          f"max per-name |hand - label| = {max(abs(hand[s] - top[s]) for s in top.index):.2e}")
    top_sorted = set(day.sort_values([SPOT_SIGNAL, "stock_id"])["stock_id"].iloc[-len(top):])
    n_ties = int(day[SPOT_SIGNAL].duplicated(keep=False).sum())
    print(f"  top-{len(top)} by direct sort on (score, stock_id) == book names: {top_sorted == set(top.index)}; "
          f"tied score rows that day: {n_ties}")
    # turnover and cost by explicit loop
    prev_hand = {sid: hand_fwd(sid, t_prev)[0] for sid in prev.index}
    R = sum(prev_hand.values()) / len(prev_hand)
    drift = {sid: (1 / len(prev_hand)) * (1 + r) / (1 + R) for sid, r in prev_hand.items()}
    new = {sid: 1 / len(top) for sid in top.index}
    trade_date = sessions[sessions.get_loc(t) + 1]
    bucket_full = panel.set_index(["date", "stock_id"])["liq_bucket"]
    tov, cost, n_fallback = 0.0, 0.0, 0
    for sid in sorted(set(drift) | set(new)):
        dw = abs(new.get(sid, 0.0) - drift.get(sid, 0.0))
        tov += dw / 2
        key = (trade_date, sid)
        if key in bucket_full.index and pd.notna(bucket_full.loc[key]):
            b = bucket_full.loc[key]
        else:   # not a member on the trade day: last earlier panel bucket
            n_fallback += 1
            hist = panel[(panel["stock_id"] == sid) & (panel["date"] <= trade_date)].sort_values("date")
            b = hist["liq_bucket"].dropna().iloc[-1]
        cost += dw * cost_per_side(b, "base")
    kept = len(set(drift) & set(new))
    print(f"  turnover by hand: previous book {len(drift)} names, new {len(new)}, kept {kept}, "
          f"bucket fallbacks {n_fallback}")
    print(f"  turnover hand = {tov:.10f}, pipeline = {per['top_turnover'].iloc[SPOT_PERIOD]:.10f}")
    print(f"  base cost hand = {cost:.10f}, pipeline = {per['top_cost_base'].iloc[SPOT_PERIOD]:.10f} "
          f"(trade session {trade_date.date()})")

    # (3) leakage
    print("\n[leakage]")
    r0 = per.iloc[SPOT_PERIOD]
    nxt = per.iloc[SPOT_PERIOD + 1]
    print(f"  period {SPOT_PERIOD}: scores dated {r0['date'].date()} (rebalance), entry close {r0['trade_date'].date()}"
          f" (t+1), exit close {r0['exit_date'].date()} (t+21); next rebalance {nxt['date'].date()} enters "
          f"{nxt['trade_date'].date()} = this exit: {nxt['trade_date'] == r0['exit_date']}")
    for p in head.values():
        k = sessions.get_indexer(p["date"])
        assert (sessions[k + 1] == p["trade_date"]).all() and (sessions[k + 21] == p["exit_date"]).all()
        assert (np.diff(k) == STEP).all()
    print("  asserted for all signals/periods: trade = t+1, exit = t+21 sessions, rebalances 20 sessions apart, "
          "exit(k) = entry(k+1); scores: test_year == year on every row (asserted at load)")
    print(f"  last rebalance used {per['date'].max().date()} exits {per['exit_date'].max().date()} <= dev end")

    # (4) universe
    print("\n[universe]")
    spells = pd.read_csv(repo_path("data/reference/nifty500_membership.csv"), parse_dates=["start", "end"])
    held = []
    for s, p in head.items():
        for q in (1, N_DECILES):
            for b in head_books[s][q]:
                held.append(pd.DataFrame({"signal": s, "decile": q, "date": b["date"], "stock_id": b["returns"].index}))
    held = pd.concat(held, ignore_index=True)
    m = held.merge(spells, on="stock_id", how="left")
    m["in_spell"] = (m["date"] >= m["start"]) & (m["end"].isna() | (m["date"] < m["end"]))
    ok = m.groupby(["signal", "decile", "date", "stock_id"])["in_spell"].any()
    print(f"  {len(ok):,} held (signal, decile, date, stock) rows; all inside a membership spell: {bool(ok.all())}")
    assert ok.all()
    # a named exiter that was held before it left the index
    # candidates: stocks whose final membership spell ended before END and never re-entered before END
    last_spell = spells.sort_values("start").groupby("stock_id").agg(last_start=("start", "max"),
                                                                     any_open=("end", lambda e: e.isna().any()))
    gone = last_spell[(~last_spell["any_open"]) | (last_spell["last_start"] > END)].index
    ex = m[m["in_spell"] & m["end"].notna() & (m["end"] <= END) & m["stock_id"].isin(gone)].copy()
    ex = ex[~ex["stock_id"].isin(spells[(spells["start"] > spells.groupby("stock_id")["start"].transform("min"))
                                        & (spells["start"] <= END)]["stock_id"])]     # exactly one spell to END
    ex["days_to_exit"] = (ex["end"] - ex["date"]).dt.days
    cand = ex.sort_values("days_to_exit").drop_duplicates("stock_id").iloc[0]
    print(f"  spells of {cand['stock_id']}: " + "; ".join(
        f"{r.start.date()}..{'open' if pd.isna(r.end) else r.end.date()}"
        for r in spells[spells["stock_id"] == cand["stock_id"]].itertuples()))
    later = held[(held["stock_id"] == cand["stock_id"]) & (held["date"] >= cand["end"])]
    pxx = pq.read_table(interim() / "prices.parquet", columns=["stock_id", "date"],
                        filters=[("stock_id", "==", cand["stock_id"])]).to_pandas()
    n_after = int(((pxx["date"] >= cand["end"]) & (pxx["date"] <= END)).sum())
    print(f"  {cand['stock_id']}: held in {cand['signal']} decile {cand['decile']} on {cand['date'].date()}; "
          f"membership ends {cand['end'].date()} (exclusive); traded {n_after} sessions after that to {END.date()}; "
          f"held on/after exit in any book: {len(later)}")
    # cash rule: a held name whose label runs past its last trade
    flag = df.set_index(["date", "stock_id"])[["exit_after_last_trade_20", "entry_after_last_trade", "fwd_20"]]
    hf = held.join(flag, on=["date", "stock_id"])
    hf = hf[hf["exit_after_last_trade_20"]]
    print(f"  held names with exit_after_last_trade_20 (top/bottom books, all 4 signals): {len(hf)}")
    if len(hf):
        print(hf.to_string(index=False))
        c = hf[~hf["entry_after_last_trade"]].iloc[0] if (~hf["entry_after_last_trade"]).any() else hf.iloc[0]
        sp = pq.read_table(interim() / "prices.parquet", columns=["stock_id", "date", "adj_close"],
                           filters=[("stock_id", "==", c["stock_id"])]).to_pandas().sort_values("date")
        last = sp["date"].max()
        k = sessions.get_loc(c["date"])
        e1, e2 = sessions[k + 1], sessions[k + 21]
        p1 = float(sp.loc[sp["date"] <= e1, "adj_close"].astype("float64").iloc[-1])
        p_last = float(sp["adj_close"].astype("float64").iloc[-1])
        print(f"  example {c['stock_id']} held ({c['signal']}, decile {c['decile']}) from {c['date'].date()}: "
              f"entry {e1.date()} at {p1:.4f}, last trade {last.date()} at {p_last:.4f}, exit session {e2.date()} -> "
              f"hand return {p_last / p1 - 1:.6f} vs label {c['fwd_20']:.6f} (cash at last price after {last.date()})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-log", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    main(a.force_log, a.no_log)
    sys.exit(0)
