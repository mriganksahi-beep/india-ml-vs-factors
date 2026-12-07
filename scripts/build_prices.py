"""Parse downloaded bhavcopies into one adjusted daily panel.

Steps
1. Parse every zip (both NSE formats) keeping series EQ/BE/BZ, one row per symbol-day.
2. Map each symbol, as of its date, to a stable stock id (NSE symbol-change file).
3. Read NSE's corporate-action lists (Bc files in the daily PR archive), parse
   split/bonus/consolidation factors, and compute adjusted daily returns and
   backward-adjusted prices (see imvf.data.adjust for the rules). Events missing
   from those lists are added from data/reference/corporate_actions_manual.csv,
   where every row cites a public source.
4. Check known events: the adjusted return on each listed ex-date must be an
   ordinary daily move. If not, the build stops.
5. Audit the trading calendar: flag sessions with unusually few traded stocks
   (Diwali muhurat, partial days) so they are never used as rebalance dates.

Outputs (data/interim/, not committed):
  prices.parquet            date, stock_id, symbol, series, isin, OHLC, prev_close, volume,
                            turnover_inr, trades, ret, adj_close
  ca_events.csv             parsed corporate actions (symbol, ex-date, factor, purpose)
  ca_review.csv             corporate-action texts that could not be read or conflict
  bc_unaligned.csv          corporate-action lines whose columns could not be located
  adjustments_audit.csv     every factor considered, its source, and whether it was applied
  symbol_changes_all.csv    NSE's symbol changes plus renames found by ISIN (used by later steps)
  return_suspects.csv       non-first-day |return| > 50%, for review (kept in the data), with
                            the stock's liquidity rank that day (1 = most traded)
  calendar_audit.csv        stocks traded per session vs local median; thin sessions flagged
"""
from __future__ import annotations

import pandas as pd

from imvf.config import load_config, repo_path
from imvf.data.adjust import add_adjusted_returns
from imvf.data.corporate_actions import (build_events, load_manual_events, merge_manual_events,
                                         parse_nse_date, read_bc_files)
from imvf.data.bhavcopy import one_row_per_symbol, parse_bhavcopy
from imvf.data.symbols import SymbolResolver, combine_symbol_changes, isin_symbol_changes, load_symbol_changes

THIN_SESSION_RATIO = 0.5   # same rule as the author's earlier calendar audit
LIQUIDITY_WINDOW = 60      # sessions of median traded value used to rank suspects
LIQUID_RANK = 600          # suspects among this many most-traded stocks are printed



def parse_raw_files(raw_dir, interim, series) -> pd.DataFrame:
    """Parse every bhavcopy zip (slow off Google Drive; scripts/cache_raw.py does this once)."""
    files = sorted(raw_dir.glob("*/*.zip"))
    if not files:
        raise SystemExit(f"no bhavcopy files under {raw_dir} and no raw cache; run the fetch scripts first")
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
    panel["date"] = panel["date"].astype("datetime64[ns]")   # same resolution as the cache path
    return panel


def load_raw_cache(cache) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the chunks written by scripts/cache_raw.py; stop if any listed chunk is missing."""
    manifest = pd.read_csv(cache / "manifest.csv")
    missing = [c for c in manifest["chunk"] if not (cache / f"{c}.parquet").exists()]
    if missing:
        raise SystemExit(f"raw cache incomplete, missing {missing}; re-run scripts/cache_raw.py")
    bhav = [c for c in manifest["chunk"] if c.startswith("bhav_")]
    bcs = [c for c in manifest["chunk"] if c.startswith("bc_")]
    panel = pd.concat([pd.read_parquet(cache / f"{c}.parquet") for c in bhav], ignore_index=True)
    panel["date"] = panel["date"].astype("datetime64[ns]")   # parquet may store microseconds
    got = manifest.set_index("chunk")["rows"]
    if len(panel) != got[bhav].sum():
        raise SystemExit(f"raw cache rows {len(panel):,} differ from manifest {got[bhav].sum():,}")
    if panel.duplicated(["date", "symbol"]).any():
        raise SystemExit("raw cache has a symbol twice on one day; chunks overlap")
    bc = pd.concat([pd.read_parquet(cache / f"{c}.parquet") for c in bcs], ignore_index=True)
    # Rows repeat across year files until their ex-date passes; keep the first listing.
    bc["_order"] = pd.to_datetime(bc["source"].str[2:8], format="%d%m%y")
    bc = (bc.sort_values("_order").drop_duplicates(["symbol", "ex_date_text", "purpose"])
          .drop(columns="_order").reset_index(drop=True))
    bc["ex_date"] = bc.pop("ex_date_text").map(parse_nse_date)
    un = [pd.read_csv(f) for f in sorted(cache.glob("bc_unaligned_*.csv"))]
    unaligned = pd.concat(un, ignore_index=True) if un else pd.DataFrame(columns=["source", "line"])
    return panel, bc[["symbol", "ex_date", "purpose", "source"]], unaligned


def main() -> None:
    cfg = load_config()
    raw_dir = repo_path(cfg["paths"]["raw_bhavcopy"])
    interim = repo_path(cfg["paths"]["interim"])
    interim.mkdir(parents=True, exist_ok=True)
    series = cfg["bhavcopy"]["series"]

    cache = interim / "raw_cache"
    if (cache / "manifest.csv").exists():
        panel, bc, unaligned = load_raw_cache(cache)
        print(f"read raw cache: {panel['date'].nunique()} sessions, {len(panel):,} rows, "
              f"{panel['symbol'].nunique()} symbols; {len(bc):,} distinct corporate-action rows")
    else:
        panel = parse_raw_files(raw_dir, interim, series)
        bc, unaligned = read_bc_files(raw_dir.parent / "pr")
        print(f"parsed {panel['date'].nunique()} sessions, {len(panel):,} rows, {panel['symbol'].nunique()} symbols")

    changes = combine_symbol_changes(
        load_symbol_changes(str(repo_path(cfg["paths"]["reference"]) / "symbol_changes.csv")),
        isin_symbol_changes(panel))
    # Every later step (membership, research) resolves symbols with this same table.
    changes.to_csv(interim / "symbol_changes_all.csv", index=False)
    panel["stock_id"] = SymbolResolver(changes).resolve_frame(panel)
    dup = panel.duplicated(["date", "stock_id"])
    if dup.any():
        sample = panel.loc[dup, ["date", "symbol", "stock_id"]].head(10)
        raise SystemExit(f"{dup.sum()} rows map two symbols to one stock on the same day:\n{sample}")

    resolver = SymbolResolver(changes)
    unaligned.to_csv(interim / "bc_unaligned.csv", index=False)
    print(f"corporate-action lines that could not be read: {len(unaligned)} (listed in bc_unaligned.csv)")
    ca_events, ca_review = build_events(bc)
    ca_events["stock_id"] = [resolver.resolve(s, d) for s, d in zip(ca_events["symbol"], ca_events["ex_date"])]
    manual = load_manual_events(repo_path(cfg["paths"]["reference"]) / "corporate_actions_manual.csv")
    manual["stock_id"] = [resolver.resolve(s, d) for s, d in zip(manual["symbol"], manual["ex_date"])]
    ca_events = merge_manual_events(ca_events, manual, key="stock_id")
    print(f"manual corporate actions added (each with a cited source): {len(manual)}")
    print(f"corporate-action list rows: {len(bc):,}; price-adjusting events: {len(ca_events)}; "
          f"needing review: {len(ca_review)}")
    print(ca_events["kind"].value_counts().to_string())

    panel, audit, suspects = add_adjusted_returns(panel, ca_events, id_col="stock_id",
                                                  tolerance=cfg["adjustment"]["ca_tolerance"])
    print(audit.groupby(["source", "applied"]).size().rename("factors").to_string())
    print(f"return suspects (|daily return| > 50% after adjustment): {len(suspects)}")
    # Rank each stock by trailing median traded value (strictly before the day) to see
    # which suspects could matter for a Nifty 500-sized universe.
    panel["_liq"] = (panel.groupby("stock_id")["turnover_inr"]
                     .transform(lambda s: s.shift(1).rolling(LIQUIDITY_WINDOW, min_periods=20).median()))
    panel["_liq_rank"] = panel.groupby("date")["_liq"].rank(ascending=False, method="min")
    suspects = suspects.merge(panel[["stock_id", "date", "_liq_rank"]], on=["stock_id", "date"], how="left")
    suspects = suspects.rename(columns={"_liq_rank": "liquidity_rank"}).sort_values("liquidity_rank")
    panel = panel.drop(columns=["_liq", "_liq_rank"])
    liquid = suspects[suspects["liquidity_rank"] <= LIQUID_RANK]
    print(f"suspects among the {LIQUID_RANK} most-traded stocks that day: {len(liquid)}")
    if len(liquid):
        print(liquid.to_string(index=False))

    known = []
    for sid, day, what in cfg["adjustment"]["known_events"]:
        row = panel[(panel["stock_id"] == sid) & (panel["date"] == pd.Timestamp(day))]
        ret = float(row["ret"].iloc[0]) if len(row) else float("nan")
        known.append((sid, day, what, ret))
        print(f"known event {sid} {day} ({what}): adjusted return {ret:+.2%}")
    for sid, day, what in cfg["adjustment"].get("demerger_checks", []):
        row = panel[(panel["stock_id"] == sid) & (panel["date"] == pd.Timestamp(day))]
        ret = float(row["ret"].iloc[0]) if len(row) else float("nan")
        listed = ((ca_events["stock_id"] == sid) & (ca_events["kind"] == "demerger")).any()
        print(f"demerger check {sid} {day} ({what}): adjusted return {ret:+.2%}; "
              f"demerger in NSE list: {'yes' if listed else 'NO - check ca_review.csv / purpose text'}")
    failed_known = [k for k in known if not abs(k[3]) < 0.15]
    if failed_known:
        raise SystemExit(f"known events not adjusted correctly: {failed_known} (nothing written)")

    counts = panel.groupby("date")["stock_id"].nunique().rename("n_traded").to_frame()
    counts["local_median"] = counts["n_traded"].rolling(21, center=True, min_periods=5).median()
    counts["coverage"] = counts["n_traded"] / counts["local_median"]
    counts["thin_session"] = counts["coverage"] < THIN_SESSION_RATIO
    print(f"sessions: {len(counts)}; thin sessions flagged: {int(counts['thin_session'].sum())}")

    float_cols = ["open", "high", "low", "close", "prev_close", "ret", "adj_close"]
    panel[float_cols] = panel[float_cols].astype("float32")
    panel.to_parquet(interim / "prices.parquet", index=False)
    ca_events.to_csv(interim / "ca_events.csv", index=False)
    ca_review.to_csv(interim / "ca_review.csv", index=False)
    audit.to_csv(interim / "adjustments_audit.csv", index=False)
    suspects.to_csv(interim / "return_suspects.csv", index=False)
    counts.to_csv(interim / "calendar_audit.csv")


if __name__ == "__main__":
    main()
