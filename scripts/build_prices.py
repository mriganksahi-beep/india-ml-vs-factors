"""Parse downloaded bhavcopies into one adjusted daily panel.

Steps
1. Parse every zip (both NSE formats) keeping series EQ/BE/BZ, one row per symbol-day.
2. Map each symbol, as of its date, to a stable stock id (NSE symbol-change file).
3. Detect corporate-action adjustments from NSE's previous close; compute
   adjusted daily returns and backward-adjusted prices.
4. Audit the trading calendar: flag sessions with unusually few traded stocks
   (Diwali muhurat, partial days) so they are never used as rebalance dates.

Outputs (data/interim/, not committed):
  prices.parquet            date, stock_id, symbol, series, isin, OHLC, prev_close, volume,
                            turnover_inr, trades, ret, adj_close
  adjustments_audit.csv     every detected adjustment and its factor
  return_suspects.csv       non-first-day |return| > 50%, for review (kept in the data)
  calendar_audit.csv        stocks traded per session vs local median; thin sessions flagged
"""
from __future__ import annotations

import pandas as pd

from imvf.config import load_config, repo_path
from imvf.data.adjust import add_adjusted_returns, detect_adjustments
from imvf.data.bhavcopy import one_row_per_symbol, parse_bhavcopy
from imvf.data.symbols import SymbolResolver, load_symbol_changes

THIN_SESSION_RATIO = 0.5   # same rule as the author's earlier calendar audit


def main() -> None:
    cfg = load_config()
    raw_dir = repo_path(cfg["paths"]["raw_bhavcopy"])
    interim = repo_path(cfg["paths"]["interim"])
    interim.mkdir(parents=True, exist_ok=True)
    series = cfg["bhavcopy"]["series"]

    files = sorted(raw_dir.glob("*/*.zip"))
    if not files:
        raise SystemExit(f"no bhavcopy files under {raw_dir}; run scripts/fetch_bhavcopy.py first")
    frames, failed = [], []
    for f in files:
        try:
            frames.append(parse_bhavcopy(f.read_bytes(), series))
        except Exception as exc:
            failed.append((f.name, str(exc)))
    if failed:
        fails = pd.DataFrame(failed, columns=["file", "error"])
        fails.to_csv(interim / "parse_failures.csv", index=False)
        fails["cause"] = fails["error"].str.slice(0, 90)
        summary = fails.groupby("cause")["file"].agg(["count", "min", "max"]).sort_values("count", ascending=False)
        print(summary.to_string())
        raise SystemExit(f"{len(failed)} files failed to parse; causes above, full list in parse_failures.csv (nothing written)")
    panel = one_row_per_symbol(pd.concat(frames, ignore_index=True), series)
    print(f"parsed {len(files)} sessions, {len(panel):,} rows, {panel['symbol'].nunique()} symbols")

    changes = load_symbol_changes(str(repo_path(cfg["paths"]["reference"]) / "symbol_changes.csv"))
    panel["stock_id"] = SymbolResolver(changes).resolve_frame(panel)
    dup = panel.duplicated(["date", "stock_id"])
    if dup.any():
        sample = panel.loc[dup, ["date", "symbol", "stock_id"]].head(10)
        raise SystemExit(f"{dup.sum()} rows map two symbols to one stock on the same day:\n{sample}")

    adjustments = detect_adjustments(panel, cfg["adjustment"]["ca_tolerance"], id_col="stock_id")
    panel, suspects = add_adjusted_returns(panel, id_col="stock_id")
    print(f"corporate-action adjustments detected: {len(adjustments)}; return suspects: {len(suspects)}")

    counts = panel.groupby("date")["stock_id"].nunique().rename("n_traded").to_frame()
    counts["local_median"] = counts["n_traded"].rolling(21, center=True, min_periods=5).median()
    counts["coverage"] = counts["n_traded"] / counts["local_median"]
    counts["thin_session"] = counts["coverage"] < THIN_SESSION_RATIO
    print(f"sessions: {len(counts)}; thin sessions flagged: {int(counts['thin_session'].sum())}")

    float_cols = ["open", "high", "low", "close", "prev_close", "ret", "adj_close"]
    panel[float_cols] = panel[float_cols].astype("float32")
    panel.to_parquet(interim / "prices.parquet", index=False)
    adjustments.to_csv(interim / "adjustments_audit.csv", index=False)
    suspects.to_csv(interim / "return_suspects.csv", index=False)
    counts.to_csv(interim / "calendar_audit.csv")


if __name__ == "__main__":
    main()
