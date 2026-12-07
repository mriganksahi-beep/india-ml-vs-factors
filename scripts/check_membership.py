"""Rebuild point-in-time Nifty 500 membership and measure how accurate it is.

Reads the committed, reviewed inputs:
  data/reference/nifty500_constituents_<anchor date>.csv   official anchor list
  data/reference/nifty500_events.csv                        reviewed events (with NSE source URLs)
  data/reference/symbol_changes.csv                         NSE symbol changes

Compares the rebuilt membership with
  * archived official NSE lists (public; data/interim/releases/official_lists.csv), and
  * optionally a private file of dated snapshots (--private path.csv with columns
    snapshot_date, symbol). Its detailed comparison goes to data/private/, which
    is git-ignored; nothing from it enters the committed repository.

Writes data/reference/nifty500_membership.csv (stock_id, start, end) when the
rebuild passes its consistency checks.
"""
from __future__ import annotations

import argparse

import pandas as pd

from imvf.config import load_config, repo_path
from imvf.data.membership import load_events, reconstruct
from imvf.data.symbols import SymbolResolver, load_symbol_changes


def compare(m, snaps: pd.DataFrame, resolver: SymbolResolver, label: str, show_symbols: bool) -> pd.DataFrame:
    rows = []
    for day, grp in snaps.groupby("snapshot_date"):
        day = pd.Timestamp(day)
        if day < m.coverage_start or day > m.anchor_date:
            continue
        truth = {resolver.resolve(s, day) for s in grp["symbol"]}
        ours = m.members_on(day)
        rows.append({"date": day.date(), "official": len(truth), "rebuilt": len(ours),
                     "match_rate": len(truth & ours) / len(truth),
                     "missing": sorted(truth - ours) if show_symbols else len(truth - ours),
                     "extra": sorted(ours - truth) if show_symbols else len(ours - truth)})
    res = pd.DataFrame(rows)
    if res.empty:
        print(f"{label}: no snapshots inside the rebuilt range")
    else:
        print(f"{label}: {len(res)} dates, mean match {res['match_rate'].mean():.2%}, "
              f"worst {res['match_rate'].min():.2%} on {res.loc[res['match_rate'].idxmin(), 'date']}")
    return res


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--private", help="CSV of licensed snapshots (snapshot_date, symbol); never committed")
    args = ap.parse_args()

    ref = repo_path(cfg["paths"]["reference"])
    anchors = sorted(ref.glob("nifty500_constituents_*.csv"))
    if not anchors:
        raise SystemExit("no anchor list; run scripts/fetch_reference.py")
    anchor_path = anchors[-1]
    anchor_date = pd.Timestamp(anchor_path.stem.split("_")[-1])
    anchor_df = pd.read_csv(anchor_path)
    sym_col = next(c for c in anchor_df.columns if c.strip().lower() == "symbol")

    all_changes = repo_path(cfg["paths"]["interim"]) / "symbol_changes_all.csv"
    if all_changes.exists():      # NSE's file plus ISIN-detected renames, written by build_prices.py
        resolver = SymbolResolver(pd.read_csv(all_changes, parse_dates=["change_date"]))
    else:
        resolver = SymbolResolver(load_symbol_changes(str(ref / "symbol_changes.csv")))
    events = load_events(str(ref / "nifty500_events.csv"))
    events["symbol"] = [resolver.resolve(s, d) for s, d in zip(events["symbol"], events["effective_date"])]
    anchor = [resolver.resolve(s, anchor_date) for s in anchor_df[sym_col].astype(str)]

    mcfg = cfg["membership"]
    m = reconstruct(anchor, anchor_date, events, coverage_start=cfg["sample"]["start"],
                    expected_size=mcfg["expected_size"], size_tolerance=mcfg["size_tolerance"])
    print(f"rebuilt {len(m.spells)} membership spells, {m.spells['symbol'].nunique()} distinct stocks")

    public = repo_path(cfg["paths"]["interim"]) / "releases" / "official_lists.csv"
    if public.exists():
        res = compare(m, pd.read_csv(public), resolver, "official NSE lists (public)", show_symbols=True)
        res.to_csv(repo_path(cfg["paths"]["interim"]) / "membership_vs_official.csv", index=False)
    if args.private:
        # Detail goes to data/private/ (git-ignored) so mismatches can be fixed in the
        # events file; only the summary line is printed.
        res = compare(m, pd.read_csv(args.private), resolver, "private snapshots", show_symbols=True)
        private_dir = repo_path("data/private")
        private_dir.mkdir(parents=True, exist_ok=True)
        res.to_csv(private_dir / "membership_vs_private.csv", index=False)

    m.spells.rename(columns={"symbol": "stock_id"}).to_csv(ref / "nifty500_membership.csv", index=False)
    print(f"wrote {ref / 'nifty500_membership.csv'}")


if __name__ == "__main__":
    main()
