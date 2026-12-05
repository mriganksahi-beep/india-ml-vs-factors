"""Describe the adjusted price panel: what it covers and what could bias research on it.

Reads data/interim/prices.parquet (from build_prices.py) and writes
data/interim/data_report.md, small enough to read in one go. Nothing is changed.

Sections: coverage by year, liquidity of the most-traded 500 stocks, return
sanity, trading gaps (suspensions), stocks that stop trading (delistings,
mergers, suspensions: the data cannot tell which), and price sanity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from imvf.config import load_config, repo_path

TOP_N = 500                 # size of a Nifty 500-like liquid universe
LIQ_WINDOW = 60             # sessions of median traded value used for liquidity ranks
GAP_SESSIONS = 5            # a gap longer than this between two trades counts as a suspension
END_BUFFER = 20             # a stock whose last trade is this many sessions before the end has stopped trading
CRORE = 1e7


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
    return "\n".join(lines)


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.0f}"
    return str(v)


def main() -> None:
    cfg = load_config()
    interim = repo_path(cfg["paths"]["interim"])
    p = pd.read_parquet(interim / "prices.parquet")
    p = p.sort_values(["stock_id", "date"]).reset_index(drop=True)
    sessions = pd.Index(np.sort(p["date"].unique()))
    sess_no = pd.Series(np.arange(len(sessions)), index=sessions)
    p["sess"] = sess_no.reindex(p["date"]).to_numpy()
    p["year"] = p["date"].dt.year
    out = []

    built = pd.Timestamp((interim / "prices.parquet").stat().st_mtime, unit="s")
    out.append("# Price panel report\n")
    out.append(f"- prices.parquet written {built:%Y-%m-%d %H:%M} UTC")
    out.append(f"- sessions: {len(sessions):,} ({sessions[0]:%Y-%m-%d} to {sessions[-1]:%Y-%m-%d})")
    out.append(f"- stock-days: {len(p):,}; stocks (stock_id): {p['stock_id'].nunique():,}; "
               f"symbols as traded: {p['symbol'].nunique():,}")
    out.append(f"- series share: {p['series'].value_counts(normalize=True).round(4).to_dict()}")
    out.append("- returns are price returns: cash dividends are not added back (special dividends "
               "listed in the manual file are)\n")

    # Liquidity rank on trailing median traded value, strictly before the day.
    p["liq"] = (p.groupby("stock_id")["turnover_inr"]
                .transform(lambda s: s.shift(1).rolling(LIQ_WINDOW, min_periods=20).median()))
    p["liq_rank"] = p.groupby("date")["liq"].rank(ascending=False, method="first")
    top = p[p["liq_rank"] <= TOP_N]

    # 1. Coverage by year
    by_day = p.groupby("date").agg(n=("stock_id", "size"),
                                   n_1cr=("turnover_inr", lambda s: int((s >= CRORE).sum())))
    by_day["year"] = by_day.index.year
    yr = by_day.groupby("year").agg(sessions=("n", "size"), stocks_per_day=("n", "median"),
                                    stocks_over_1cr_per_day=("n_1cr", "median"))
    yr["trades_missing"] = p.groupby("year")["trades"].apply(lambda s: s.isna().mean())
    yr["zero_volume_rows"] = p.groupby("year")["volume"].apply(lambda s: (s <= 0).mean())
    yr[f"top{TOP_N}_median_value_cr"] = top.groupby("year")["turnover_inr"].median() / CRORE
    yr[f"top{TOP_N}_cutoff_value_cr"] = (p[p["liq_rank"] == TOP_N].groupby("year")["liq"].median() / CRORE)
    out.append("## 1. Coverage by year\n")
    out.append(f"`top{TOP_N}`: the {TOP_N} stocks with the highest trailing {LIQ_WINDOW}-session median "
               "traded value that day, a stand-in until the Nifty 500 membership is built. "
               "Values in ₹ crore per day.\n")
    out.append(md_table(yr.reset_index()))

    # 2. Returns
    r = p["ret"]
    first_day = p.groupby("stock_id").cumcount() == 0
    q = r.quantile([0.0001, 0.001, 0.01, 0.5, 0.99, 0.999, 0.9999])
    out.append("\n## 2. Daily returns (after adjustment)\n")
    out.append(f"- missing returns: {int(r.isna().sum()):,} (first days of a stock: {int(first_day.sum()):,})")
    out.append("- quantiles: " + ", ".join(f"{k:.2%}: {v:+.2%}" for k, v in q.items()))
    for th in (0.2, 0.5):
        allp = int((r.abs() > th).sum())
        tp = int((top["ret"].abs() > th).sum())
        out.append(f"- |return| > {th:.0%}: {allp:,} stock-days in all stocks, {tp:,} in top{TOP_N}")
    t = top["ret"].dropna()
    out.append(f"- top{TOP_N}: mean daily return {t.mean():+.4%}, std {t.std():.3%}, "
               f"share of exact zero returns {(t == 0).mean():.2%}")

    # 3. Gaps between trades (suspensions, trade-for-trade, illiquidity)
    p["gap"] = p.groupby("stock_id")["sess"].diff()
    gaps = p["gap"] > GAP_SESSIONS
    tgaps = gaps[p["liq_rank"] <= TOP_N]
    out.append("\n## 3. Gaps between trades\n")
    out.append(f"- returns spanning more than {GAP_SESSIONS} sessions: {int(gaps.sum()):,} "
               f"({int(tgaps.sum()):,} in top{TOP_N}); such a return covers the whole gap, so a model "
               "label or feature built on it is stale")
    g = p.loc[gaps, ["stock_id", "date", "gap", "ret", "liq_rank"]].sort_values("liq_rank").head(15)
    out.append("\n" + md_table(g))

    # 4. Stocks that stop trading
    last = p.groupby("stock_id").agg(first=("sess", "min"), last=("sess", "max"),
                                     last_date=("date", "max"), last_ret=("ret", "last"),
                                     was_top=("liq_rank", lambda s: bool((s <= TOP_N).any())))
    stopped = last[last["last"] < len(sessions) - 1 - END_BUFFER]
    out.append("\n## 4. Stocks that stop trading before the end\n")
    out.append(f"- {len(stopped):,} of {len(last):,} stocks stop trading; {int(stopped['was_top'].sum()):,} "
               f"of them were in top{TOP_N} at some point")
    out.append("- the data has no delisting return: whatever happened after the last trade "
               "(merger payout, buyback, wipe-out) is missing, so forward-return labels for the "
               "last days of these stocks need an explicit rule")
    sy = stopped.groupby(stopped["last_date"].dt.year).agg(stopped=("was_top", "size"),
                                                           of_which_once_top=("was_top", "sum"))
    out.append("\n" + md_table(sy.reset_index().rename(columns={"last_date": "year"})))

    # 5. Price sanity
    bad_hl = (p["close"] > p["high"] * 1.0001) | (p["close"] < p["low"] * 0.9999)
    out.append("\n## 5. Price sanity\n")
    out.append(f"- non-positive close: {int((p['close'] <= 0).sum()):,}; close outside [low, high]: "
               f"{int(bad_hl.sum()):,}; missing close: {int(p['close'].isna().sum()):,}")
    ratio = p["adj_close"] / p["close"]
    out.append(f"- adj_close / close: min {ratio.min():.4g}, median {ratio.median():.4g}, max {ratio.max():.4g} "
               "(below 1 before splits and bonuses, as expected for backward adjustment)")
    out.append(f"- stocks with price under ₹1 on some day: {p.loc[p['close'] < 1, 'stock_id'].nunique():,}")

    # 6. Remaining large moves among liquid stocks
    sus = pd.read_csv(interim / "return_suspects.csv")
    if "liquidity_rank" in sus.columns:
        liquid = sus[sus["liquidity_rank"] <= 600]
        out.append(f"\n## 6. |return| > 50% among the 600 most-traded stocks: {len(liquid)}\n")
        out.append(md_table(liquid))

    text = "\n".join(out) + "\n"
    (interim / "data_report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
