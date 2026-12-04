"""Point-in-time Nifty 500 membership from official NSE announcements.

Inputs (both public, both committed under data/reference/):

* an anchor list: the official constituent file on a known date, and
* an events file: every inclusion and exclusion since the sample start, one
  row per stock per change, each with the URL of the NSE Indices press release
  it comes from.

Membership is rebuilt by starting from the anchor and undoing events backwards
in time. Every step is checked: a stock being "un-included" must currently be a
member, a stock being "un-excluded" must not be, and index size must stay near
500. A violation means an event is missing or wrong, and raises.

Timing convention. NSE announces changes several weeks ahead and states they are
"effective from E (close of E-1)". A stock included effective E is a member on
trading days >= E; one excluded effective E is a member up to E-1. A model that
forms its universe on day t uses members(t), which was public knowledge weeks
earlier, so no future information is used.

All symbols must already be stable ids (see symbols.SymbolResolver).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

EVENT_COLUMNS = ["effective_date", "symbol", "action", "announcement_date", "source_url", "note"]
ACTIONS = {"include", "exclude"}


def load_events(path: str) -> pd.DataFrame:
    ev = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in EVENT_COLUMNS if c not in ev.columns]
    if missing:
        raise ValueError(f"events file missing columns {missing}")
    ev["symbol"] = ev["symbol"].str.strip().str.upper()
    ev["action"] = ev["action"].str.strip().str.lower()
    bad = ~ev["action"].isin(ACTIONS)
    if bad.any():
        raise ValueError(f"unknown actions: {ev.loc[bad, 'action'].unique().tolist()}")
    ev["effective_date"] = pd.to_datetime(ev["effective_date"], format="%Y-%m-%d")
    if (ev["source_url"].str.len() == 0).any():
        raise ValueError("every event needs a source_url")
    dup = ev.duplicated(["effective_date", "symbol", "action"])
    if dup.any():
        raise ValueError(f"duplicate events: {ev.loc[dup, ['effective_date', 'symbol']].head().to_dict('records')}")
    return ev.sort_values("effective_date").reset_index(drop=True)


@dataclass(frozen=True)
class Membership:
    """Membership spells: a stock is a member on dates in [start, end).

    ``start`` equal to ``coverage_start`` means "member since at least the start
    of event coverage"; ``end`` NaT means still a member at the anchor date.
    """
    spells: pd.DataFrame
    coverage_start: pd.Timestamp
    anchor_date: pd.Timestamp
    size_path: pd.DataFrame  # index size after each effective date, for audit

    def members_on(self, day: pd.Timestamp | str) -> set[str]:
        day = pd.Timestamp(day)
        if day < self.coverage_start or day > self.anchor_date:
            raise ValueError(f"{day.date()} outside reconstructed range "
                             f"{self.coverage_start.date()}..{self.anchor_date.date()}")
        s = self.spells
        live = (s["start"] <= day) & (s["end"].isna() | (s["end"] > day))
        return set(s.loc[live, "symbol"])

    def mask(self, panel: pd.DataFrame, id_col: str = "stock_id") -> pd.Series:
        """Boolean Series: is each (date, stock) row an index member that day?"""
        left = panel[[id_col, "date"]].reset_index()
        joined = left.merge(self.spells, left_on=id_col, right_on="symbol", how="inner")
        live = (joined["date"] >= joined["start"]) & (joined["end"].isna() | (joined["date"] < joined["end"]))
        member_rows = joined.loc[live, "index"].unique()
        out = pd.Series(False, index=panel.index)
        out.loc[member_rows] = True
        return out


def reconstruct(anchor_symbols: list[str], anchor_date: str | pd.Timestamp,
                events: pd.DataFrame, coverage_start: str | pd.Timestamp,
                expected_size: int = 500, size_tolerance: int = 5) -> Membership:
    """Rebuild membership spells between coverage_start and anchor_date."""
    anchor_date, coverage_start = pd.Timestamp(anchor_date), pd.Timestamp(coverage_start)
    members: dict[str, pd.Timestamp | None] = {s.strip().upper(): None for s in anchor_symbols}
    if len(members) != len(anchor_symbols):
        raise ValueError("duplicate symbols in anchor list")

    if abs(len(members) - expected_size) > size_tolerance:
        raise ValueError(f"anchor list has {len(members)} stocks, expected {expected_size}+/-{size_tolerance}")

    ev = events[(events["effective_date"] > coverage_start) & (events["effective_date"] <= anchor_date)]
    spells: list[dict] = []
    sizes = [{"date": anchor_date, "size": len(members)}]

    for eff, day_events in sorted(ev.groupby("effective_date"), key=lambda kv: kv[0], reverse=True):
        inc = set(day_events.loc[day_events["action"] == "include", "symbol"])
        exc = set(day_events.loc[day_events["action"] == "exclude", "symbol"])
        both = inc & exc
        if both:
            raise ValueError(f"{eff.date()}: {sorted(both)} both included and excluded")
        for sym in sorted(inc):           # undo inclusions: they were not members before eff
            if sym not in members:
                raise ValueError(f"{eff.date()}: {sym} included, but not a member after that date "
                                 f"- an exclusion of {sym} between {eff.date()} and the anchor is missing")
            spells.append({"symbol": sym, "start": eff, "end": members.pop(sym)})
        for sym in sorted(exc):           # undo exclusions: they were members before eff
            if sym in members:
                raise ValueError(f"{eff.date()}: {sym} excluded, but still a member after that date "
                                 f"- an inclusion of {sym} between {eff.date()} and the anchor is missing")
            members[sym] = eff
        size_before = len(members)
        if abs(size_before - expected_size) > size_tolerance:
            raise ValueError(f"index size {size_before} just before {eff.date()} is outside "
                             f"{expected_size}+/-{size_tolerance}: events around this date are incomplete")
        sizes.append({"date": eff, "size": size_before})

    for sym, end in members.items():
        spells.append({"symbol": sym, "start": coverage_start, "end": end})

    spells_df = pd.DataFrame(spells, columns=["symbol", "start", "end"])
    spells_df["end"] = pd.to_datetime(spells_df["end"])
    spells_df = spells_df.sort_values(["symbol", "start"]).reset_index(drop=True)
    size_path = pd.DataFrame(sizes).sort_values("date").reset_index(drop=True)
    return Membership(spells_df, coverage_start, anchor_date, size_path)
