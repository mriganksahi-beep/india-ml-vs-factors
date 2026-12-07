"""Stable stock identifiers across NSE symbol changes.

NSE renames trading symbols (e.g. after a change of company name). Bhavcopy rows,
index announcements and today's constituent list each use the symbol that was
valid on their own date. To follow one company through time, every symbol
observed on a date is resolved forward to its *latest* symbol, which becomes
the stable id.

Source: NSE's public symbol-change file (old symbol, new symbol, date of change).
Resolution is date-aware, so a symbol that was later reused by a different
company is not merged with it.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd


def load_symbol_changes(path: str) -> pd.DataFrame:
    """Read NSE's symbol-change CSV into columns old, new, change_date.

    The file has four columns (company, old symbol, new symbol, date). Header
    wording has varied, so columns are taken by position and the first row is
    dropped if it is a header.
    """
    raw = pd.read_csv(path, header=None, dtype=str, encoding="latin-1")
    if raw.shape[1] < 4:
        raise ValueError(f"symbol-change file has {raw.shape[1]} columns, expected 4")
    raw = raw.iloc[:, :4]
    raw.columns = ["company", "old", "new", "change_date"]
    parsed = pd.to_datetime(raw["change_date"].str.strip(), errors="coerce", dayfirst=True, format="mixed")
    if pd.isna(parsed.iloc[0]):
        raw, parsed = raw.iloc[1:], parsed.iloc[1:]
    if parsed.isna().any():
        bad = raw.loc[parsed.isna()].head(5).to_dict("records")
        raise ValueError(f"unparseable change dates, e.g. {bad}")
    out = pd.DataFrame({
        "old": raw["old"].str.strip().str.upper(),
        "new": raw["new"].str.strip().str.upper(),
        "change_date": parsed,
    })
    self_maps = out["old"] == out["new"]
    if self_maps.any():
        # Rows renaming a symbol to itself carry no information and would loop.
        print(f"symbol changes: ignoring {int(self_maps.sum())} rows that map a symbol to itself "
              f"(e.g. {out.loc[self_maps, 'old'].head(3).tolist()})")
        out = out[~self_maps]
    return out.sort_values("change_date").reset_index(drop=True)


class SymbolResolver:
    """Map (symbol, observation date) to the stock's latest symbol."""

    def __init__(self, changes: pd.DataFrame):
        self._by_old: dict[str, list[tuple[pd.Timestamp, str]]] = {}
        for row in changes.itertuples(index=False):
            self._by_old.setdefault(row.old, []).append((row.change_date, row.new))
        for lst in self._by_old.values():
            lst.sort()

    def resolve(self, symbol: str, as_of: datetime | pd.Timestamp) -> str:
        """Follow renames effective on or after ``as_of``.

        A row observed on date d under symbol S belongs to whichever company
        held S on d; the first rename of S after d gives that company's next
        symbol, and so on from that rename's date.
        """
        current, when = symbol.strip().upper(), pd.Timestamp(as_of)
        seen = set()
        first = True
        while True:
            # The first rename may fall on the observation date itself; each later
            # one must come strictly after the previous rename, so a rename and its
            # reversal on the same day cannot loop.
            nxt = next(((d, new) for d, new in self._by_old.get(current, [])
                        if (d >= when if first else d > when)), None)
            first = False
            if nxt is None:
                return current
            key = (current, nxt[0])
            if key in seen:
                raise ValueError(f"cycle in symbol changes starting at {symbol}")
            seen.add(key)
            when, current = nxt

    def resolve_frame(self, df: pd.DataFrame, symbol_col: str = "symbol", date_col: str = "date") -> pd.Series:
        """Vectorised-enough resolution for a panel: resolve each unique (symbol, date) once."""
        pairs = df[[symbol_col, date_col]].drop_duplicates()
        affected = pairs[pairs[symbol_col].isin(self._by_old)]
        mapping = {(s, d): self.resolve(s, d) for s, d in affected.itertuples(index=False)}
        keys = list(zip(df[symbol_col], df[date_col]))
        return pd.Series([mapping.get(k, k[0]) for k in keys], index=df.index, name="stock_id")


def isin_symbol_changes(panel: pd.DataFrame, report_gap_days: int = 30,
                        issuer_gap_days: int = 60) -> pd.DataFrame:
    """Symbol changes visible in the prices.

    NSE's symbol-change file misses some renames (e.g. PHILIPCARB -> PCBL in 2022).

    1. Same ISIN under two symbols, one after the other: a rename, dated at the new
       symbol's first trade. Switches after a long pause are printed (suspensions,
       relistings; still the same security).
    2. A face-value change issues a new ISIN; if the symbol changes at the same time
       (CASTROL -> CASTROLIND, 2014) only the issuer part of the ISIN survives
       (first 9 characters, e.g. INE172A01 = issuer INE172A, equity "01"). Two
       symbols of one issuer's equity trading one after the other within
       ``issuer_gap_days`` are treated as one stock.

    Rows without an ISIN (early bhavcopy files) cannot be used.
    """
    spans = (panel.dropna(subset=["isin"]).groupby(["isin", "symbol"])["date"]
             .agg(first="min", last="max").reset_index())
    rows = []

    def consecutive(groups, max_gap, how):
        for key, g in groups:
            r = g.sort_values("first").to_dict("records")
            for a, b in zip(r, r[1:]):
                gap = (b["first"] - a["last"]).days
                if a["symbol"] != b["symbol"] and a["last"] < b["first"] and (max_gap is None or gap <= max_gap):
                    rows.append({"old": a["symbol"], "new": b["symbol"], "change_date": b["first"],
                                 "isin": key, "gap_days": gap, "how": how})

    consecutive(spans.groupby("isin", sort=False), None, "same ISIN")
    by_symbol = spans.groupby("symbol").agg(first=("first", "min"), last=("last", "max"),
                                            isin=("isin", "last")).reset_index()
    # Company equity only (INE...01...): ETF and fund units (INF...) are left to rule 1.
    by_symbol = by_symbol[by_symbol["isin"].str.startswith("INE") & (by_symbol["isin"].str[7:9] == "01")]
    by_symbol["issuer"] = by_symbol["isin"].str[:9]
    seen = {(r["old"], r["new"]) for r in rows}
    before = len(rows)
    consecutive(by_symbol.groupby("issuer", sort=False), issuer_gap_days, "same issuer, new ISIN")
    renamed = {o for o, _ in seen}          # a symbol already renamed by rule 1 keeps that rename
    rows = rows[:before] + [r for r in rows[before:] if (r["old"], r["new"]) not in seen and r["old"] not in renamed]
    out = pd.DataFrame(rows, columns=["old", "new", "change_date", "isin", "gap_days", "how"])
    long_gap = out[(out["how"] == "same ISIN") & (out["gap_days"] > report_gap_days)]
    if len(long_gap):
        print(f"ISIN renames after more than {report_gap_days} days without trading "
              f"(kept as the same security): {long_gap[['old', 'new', 'change_date', 'gap_days']].to_dict('records')}")
    issuer = out[out["how"] != "same ISIN"]
    if len(issuer):
        print(f"renames with a new ISIN of the same issuer: {issuer[['old', 'new', 'change_date']].to_dict('records')}")
    return out.drop_duplicates(["old", "new"]).sort_values("change_date").reset_index(drop=True)


def combine_symbol_changes(nse: pd.DataFrame, from_isin: pd.DataFrame) -> pd.DataFrame:
    """NSE's file plus ISIN-detected renames it lacks (matched on old and new symbol)."""
    known = set(zip(nse["old"], nse["new"]))
    extra = from_isin[[(o, n) not in known for o, n in zip(from_isin["old"], from_isin["new"])]]
    print(f"symbol changes: {len(nse)} from NSE's file, {len(extra)} more found by ISIN")
    return (pd.concat([nse, extra[["old", "new", "change_date"]]], ignore_index=True)
            .sort_values("change_date").reset_index(drop=True))
