"""Build data/reference/nifty500_events.csv from NSE Indices releases and official lists.

Inputs:
  data/interim/releases/candidate_events.csv  events parsed from every release on disk
                                              (scripts/probe_index_releases.py)
  data/interim/releases/official_lists.csv    archived official Nifty 500 lists (collect_index_releases.py)
  data/reference/nifty500_constituents_*.csv  today's official list (the newest checkpoint)
  data/interim/symbol_changes_all.csv         symbol changes incl. ISIN-detected (build_prices.py)
  data/interim/prices.parquet                 first/last trade per stock and the trading calendar

Outputs:
  data/reference/nifty500_events.csv          one row per change; inferred rows say so in `note`
  data/interim/releases/membership_log.csv    dropped and inferred events with reasons
  printed: agreement with every official list before and after reconciliation

See imvf.data.membership_build for the method.
"""
from __future__ import annotations

import pandas as pd

from imvf.config import load_config, repo_path
from imvf.data.membership_build import reconcile
from imvf.data.symbols import SymbolResolver

STALE_LIST_DAYS = 60     # archived lists can lag the capture date; resolve their symbols this far back
RESCHEDULE_DAYS = 120    # same stock, same action announced twice within this window: later announcement wins
                         # (e.g. the March 2020 review, postponed by COVID to June 26, 2020)


def main() -> None:
    cfg = load_config()
    interim = repo_path(cfg["paths"]["interim"])
    ref = repo_path(cfg["paths"]["reference"])
    rel = interim / "releases"

    changes = pd.read_csv(interim / "symbol_changes_all.csv", parse_dates=["change_date"])
    R = SymbolResolver(changes)
    prices = pd.read_parquet(interim / "prices.parquet", columns=["date", "stock_id"])
    sessions = pd.DatetimeIndex(sorted(prices["date"].unique()))
    span = prices.groupby("stock_id")["date"].agg(["min", "max"])
    first_trade, last_trade = span["min"].to_dict(), span["max"].to_dict()

    # Checkpoints: archived official lists, then today's list.
    ol = pd.read_csv(rel / "official_lists.csv", parse_dates=["snapshot_date"])
    dummies = ol["symbol"].str.startswith("DUMMY")
    print(f"official lists: {ol['snapshot_date'].nunique()} dates; ignoring {int(dummies.sum())} "
          f"placeholder rows (DUMMY* symbols NSE uses during demergers)")
    ol = ol[~dummies]
    checkpoints = {}
    for d, g in ol.groupby("snapshot_date"):
        checkpoints[d] = {R.resolve(s, d - pd.Timedelta(days=STALE_LIST_DAYS)) for s in g["symbol"]}
    anchor_path = sorted(ref.glob("nifty500_constituents_*.csv"))[-1]
    anchor_date = pd.Timestamp(anchor_path.stem.split("_")[-1])
    anchor = pd.read_csv(anchor_path)
    sym_col = next(c for c in anchor.columns if c.strip().lower() == "symbol")
    checkpoints[anchor_date] = {R.resolve(s, anchor_date) for s in anchor[sym_col].astype(str)}
    never = {s for cp in checkpoints.values() for s in cp if s not in first_trade}
    if never:
        print(f"symbols in official lists with no trade in the price data (kept, no prices): {sorted(never)}")

    # Announced events, resolved to stable ids.
    ev = pd.read_csv(rel / "candidate_events.csv", dtype=str, keep_default_na=False)
    ev["effective_date"] = pd.to_datetime(ev["effective_date"], errors="coerce")
    undated = ev["effective_date"].isna()
    if undated.any():
        print(f"WARNING: {int(undated.sum())} parsed events have no effective date and are left out")
    ev = ev[~undated].copy()
    ev["symbol"] = [R.resolve(s, d) for s, d in zip(ev["symbol"], ev["effective_date"])]
    ev = ev.sort_values("announcement_date").drop_duplicates(["symbol", "action", "effective_date"], keep="last")
    # Rescheduled changes: keep the latest announcement for the same stock and action.
    ev = ev.sort_values(["symbol", "action", "effective_date"]).reset_index(drop=True)
    drop = []
    for (_, _), g in ev.groupby(["symbol", "action"]):
        rows = g.to_dict("records")
        idx = list(g.index)
        for i in range(1, len(rows)):
            gap = (rows[i]["effective_date"] - rows[i - 1]["effective_date"]).days
            if gap <= RESCHEDULE_DAYS:
                older = idx[i] if rows[i]["announcement_date"] < rows[i - 1]["announcement_date"] else idx[i - 1]
                drop.append(older)
    if drop:
        print(f"rescheduled changes: kept the later announcement, dropped {len(drop)} earlier dates")
    ev = ev.drop(index=drop)
    ev = ev[ev["effective_date"] <= anchor_date]

    events, log = reconcile(ev, checkpoints, sessions, first_trade, last_trade)
    log.to_csv(rel / "membership_log.csv", index=False)
    n_inf = int((log["kind"] == "inferred").sum())
    n_drop = int((log["kind"] == "dropped").sum())
    print(f"events: {len(events)} ({len(events) - n_inf} announced, {n_inf} inferred from official lists); "
          f"{n_drop} announced events dropped as contradicting the lists")
    print("inferred and dropped events per year:")
    print(log.assign(year=pd.to_datetime(log["effective_date"]).dt.year)
          .groupby(["year", "kind"]).size().unstack(fill_value=0).to_string())

    out = events.copy()
    out["effective_date"] = out["effective_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(ref / "nifty500_events.csv", index=False)
    print(f"wrote {ref / 'nifty500_events.csv'}")


if __name__ == "__main__":
    main()
