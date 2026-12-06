"""Corporate-action-adjusted daily returns.

NSE's bhavcopy PREVCLOSE is *not* adjusted for splits and bonuses (verified:
Reliance 2017, Infosys 2018, TCS 2018 and IRCTC 2021 show -50% to -78% on their
ex-dates). Returns are therefore computed from each stock's own last traded
close and an explicit adjustment factor:

    ret_t = close_t / (last_close * factor_t) - 1

factor_t comes from, in order of precedence:

1. NSE's corporate-action list (corporate_actions.build_events), applied on the
   stock's first trading day on or after the ex-date, and only if it moves the
   price jump towards zero. An event that does not show up in prices (e.g. a
   rescheduled ex-date listed twice) is reported, not applied.
   A "price_matched" event (truncated text, or two readings of one action)
   carries a few candidate factors; the one that brings the ex-date move
   within ``match_tolerance`` (in log terms) is applied, but only if it is the
   only such candidate. Otherwise nothing is applied and the audit says so.
2. A listed demerger: if the price falls on the stock's first trading day on or
   after the ex-date, that day's return is set to zero. The fall is value passed
   to holders as shares of the new company, not a loss; the market's move on
   that one day is lost, which is small next to a typical demerger gap.
3. NSE's own PREVCLOSE, where it differs from the last close and no listed event
   explains it.
4. Otherwise 1.

Every factor considered is returned in an audit table with its source. Cash
dividends are not adjusted: returns are price returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_adjusted_returns(panel: pd.DataFrame, ca_events: pd.DataFrame | None = None,
                         id_col: str = "stock_id", tolerance: float = 0.0005,
                         max_abs_return: float = 0.5,
                         match_tolerance: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Add ``ret`` and backward-adjusted ``adj_close``.

    ``ca_events``: columns ``id_col``, ex_date, factor, and optionally kind and
    candidates; rows with kind "demerger" or "price_matched" (factor NaN) are
    handled as described above.
    Returns (panel, audit, suspects):
      audit    every non-unit factor considered, with source and whether it was applied
      suspects non-first-day |ret| > max_abs_return after adjustment (kept, for review)
    """
    if (panel["prev_close"] <= 0).any() or (panel["close"] <= 0).any():
        bad = panel[(panel["prev_close"] <= 0) | (panel["close"] <= 0)]
        raise ValueError(f"non-positive prices in {len(bad)} rows, e.g. {bad.head(3).to_dict('records')}")

    p = panel.sort_values([id_col, "date"]).reset_index(drop=True)
    # One datetime resolution on both sides of every as-of merge (pandas 3 reads
    # parquet and parses strings at microsecond resolution, numpy defaults to ns).
    p["date"] = p["date"].astype("datetime64[ns]")
    if ca_events is not None:
        ca_events = ca_events.assign(ex_date=ca_events["ex_date"].astype("datetime64[ns]"))
    p["last_close"] = p.groupby(id_col)["close"].shift(1)
    p["last_date"] = p.groupby(id_col)["date"].shift(1)
    first = p["last_close"].isna()

    # 1. listed corporate actions, mapped to the first traded day on/after the ex-date
    ca_factor = pd.Series(1.0, index=p.index)
    audit_rows: list[dict] = []
    demerged = pd.Series(False, index=p.index)
    if ca_events is not None and len(ca_events):
        kinds = ca_events["kind"] if "kind" in ca_events else pd.Series("", index=ca_events.index)
        dm = ca_events[kinds == "demerger"][[id_col, "ex_date"]].sort_values("ex_date")
        if len(dm):
            rows_dm = p[[id_col, "date", "last_date"]].reset_index().sort_values("date")
            hit_dm = pd.merge_asof(dm, rows_dm, left_on="ex_date", right_on="date", by=id_col, direction="forward")
            hit_dm = hit_dm[hit_dm["index"].notna() & (hit_dm["last_date"] < hit_dm["ex_date"])]
            for idx in hit_dm["index"].astype(int).unique():
                ratio = p.at[idx, "close"] / p.at[idx, "last_close"]
                applied = ratio < 1.0
                demerged.at[idx] = applied
                audit_rows.append({id_col: p.at[idx, id_col], "date": p.at[idx, "date"], "factor": ratio,
                                   "source": "demerger_neutralised", "applied": bool(applied), "raw_ratio": ratio})
        price_matched = ca_events[kinds == "price_matched"]
        ca_events = ca_events[~kinds.isin(["demerger", "price_matched"])]
    else:
        price_matched = None

    rows = p[[id_col, "date", "last_date"]].reset_index().sort_values("date")

    def to_rows(ev: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Map events to the stock's first traded day on/after the ex-date (with a prior trade)."""
        hit = pd.merge_asof(ev.sort_values("ex_date"), rows, left_on="ex_date", right_on="date",
                            by=id_col, direction="forward")
        unmatched = int((hit["index"].isna() | ~(hit["last_date"] < hit["ex_date"])).sum())
        hit = hit[hit["index"].notna() & (hit["last_date"] < hit["ex_date"])].copy()
        hit["index"] = hit["index"].astype(int)
        return hit, unmatched

    if ca_events is not None and len(ca_events):
        hit, unmatched = to_rows(ca_events[[id_col, "ex_date", "factor"]])
        per_row = hit.groupby("index")["factor"].prod()
        raw_jump = np.log(p.loc[per_row.index, "close"] / p.loc[per_row.index, "last_close"])
        adjusted_jump = raw_jump - np.log(per_row)
        confirmed = adjusted_jump.abs() < raw_jump.abs()
        ca_factor.loc[per_row.index[confirmed]] = per_row[confirmed]
        for idx, f in per_row.items():
            audit_rows.append({id_col: p.at[idx, id_col], "date": p.at[idx, "date"], "factor": f,
                               "source": "nse_corporate_action", "applied": bool(confirmed[idx]),
                               "raw_ratio": float(np.exp(raw_jump[idx]))})
        if unmatched:
            print(f"corporate actions not matched to a trading day of the stock: {unmatched}")

    if price_matched is not None and len(price_matched):
        hit, unmatched = to_rows(price_matched[[id_col, "ex_date", "candidates"]])
        for idx, g in hit.groupby("index"):
            raw = float(np.log(p.at[idx, "close"] / p.at[idx, "last_close"]))
            cands = sorted({float(c) for lst in g["candidates"] for c in str(lst).split(";") if c})
            resid = sorted((abs(raw - np.log(c)), c) for c in cands)
            within = [c for r, c in resid if r < match_tolerance]
            applied = len(within) == 1 and ca_factor.at[idx] == 1.0
            if applied:
                ca_factor.at[idx] = within[0]
            audit_rows.append({id_col: p.at[idx, id_col], "date": p.at[idx, "date"],
                               "factor": within[0] if len(within) == 1 else np.nan,
                               "source": "nse_ca_price_matched", "applied": bool(applied),
                               "raw_ratio": float(np.exp(raw))})
        if unmatched:
            print(f"price-matched corporate actions not matched to a trading day: {unmatched}")

    # 2. NSE base-price resets not explained by a listed action
    nse_ratio = p["prev_close"] / p["last_close"]
    nse_reset = ~first & ((nse_ratio - 1).abs() > tolerance) & (ca_factor == 1.0) & ~demerged
    factor = ca_factor.where(~nse_reset, nse_ratio)
    for idx in p.index[nse_reset]:
        audit_rows.append({id_col: p.at[idx, id_col], "date": p.at[idx, "date"], "factor": float(nse_ratio[idx]),
                           "source": "nse_prev_close", "applied": True,
                           "raw_ratio": float(p.at[idx, "close"] / p.at[idx, "last_close"])})

    p["ret"] = p["close"] / (p["last_close"] * factor) - 1.0
    p.loc[demerged, "ret"] = 0.0
    p.loc[first, "ret"] = np.nan

    # Backward adjustment: adj_close_t = close_T / prod_{s=t+1..T}(1 + ret_s)
    log_g = np.log1p(p["ret"].fillna(0.0))
    later = log_g.groupby(p[id_col]).transform(lambda s: s[::-1].cumsum()[::-1]) - log_g
    p["adj_close"] = p.groupby(id_col)["close"].transform("last") / np.exp(later)

    suspects = p.loc[~first & (p["ret"].abs() > max_abs_return), [id_col, "date", "last_close", "close", "ret"]]
    audit = pd.DataFrame(audit_rows, columns=[id_col, "date", "factor", "source", "applied", "raw_ratio"])
    return p.drop(columns=["last_close", "last_date"]), audit, suspects.reset_index(drop=True)
