"""Corporate-action adjustment using only the bhavcopy itself.

WARNING - assumption falsified on real data (2026-12-04): NSE's bhavcopy
PREVCLOSE is NOT adjusted on split/bonus ex-dates (Reliance 2017, Infosys 2018,
TCS 2018 and IRCTC 2021 all show -50% to -78% "returns"). This module will be
replaced by adjustment from NSE's corporate-action list (scripts/fetch_pr_archive.py).
Do not use its output for research.

On an ex-date for a split, bonus or similar action, NSE publishes the stock's
previous close already adjusted (PREVCLOSE). So, for each stock,

    factor_t = prev_close_t / last_traded_close_before_t

equals 1 on ordinary days and the adjustment factor on ex-dates (0.5 for a
1:1 bonus or a 2-for-1 split). Two consequences:

* the daily return ``close_t / prev_close_t - 1`` is already corrected for
  these actions, and
* a backward-adjusted price series is the product of those returns.

Cash dividends are generally not reflected in PREVCLOSE, so returns here are
price returns, not total returns. That limitation is stated in the README.

Every detected adjustment is returned in an audit table so it can be checked
against known corporate actions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def detect_adjustments(panel: pd.DataFrame, tolerance: float, id_col: str = "symbol") -> pd.DataFrame:
    """Return one row per (stock, date) where NSE's prev_close differs from the last close.

    ``panel`` needs columns date, ``id_col``, close, prev_close, with one row per
    stock per trading day it traded.
    """
    p = panel.sort_values([id_col, "date"])
    last_close = p.groupby(id_col)["close"].shift(1)
    ratio = p["prev_close"] / last_close
    flagged = (ratio - 1).abs() > tolerance
    events = p.loc[flagged, [id_col, "date", "prev_close"]].copy()
    events["last_close"] = last_close[flagged]
    events["factor"] = ratio[flagged]
    return events.reset_index(drop=True)


def add_adjusted_returns(panel: pd.DataFrame, id_col: str = "symbol",
                         max_abs_return: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``ret`` (corporate-action-adjusted daily price return) and ``adj_close``.

    * ``ret`` is NaN on each stock's first observed day: there is no earlier
      close in the data, and the listing-day reference price is not a market price.
    * ``adj_close`` is backward-adjusted: equal to the actual close on the
      stock's last day, scaled by subsequent returns before that.

    Returns (panel_with_columns, suspects), where suspects lists non-first-day
    returns beyond ``max_abs_return`` for manual review. They are kept, not
    dropped: a real 60% move must not be deleted silently.
    """
    if (panel["prev_close"] <= 0).any() or (panel["close"] <= 0).any():
        bad = panel[(panel["prev_close"] <= 0) | (panel["close"] <= 0)]
        raise ValueError(f"non-positive prices in {len(bad)} rows, e.g. {bad.head(3).to_dict('records')}")

    p = panel.sort_values([id_col, "date"]).copy()
    first = p.groupby(id_col).cumcount() == 0
    p["ret"] = p["close"] / p["prev_close"] - 1.0
    p.loc[first, "ret"] = np.nan

    # Backward adjustment: adj_close_t = close_T / prod_{s=t+1..T}(1 + ret_s)
    growth = (1.0 + p["ret"].fillna(0.0))
    log_g = np.log(growth)
    later = log_g.groupby(p[id_col]).transform(lambda s: s[::-1].cumsum()[::-1]) - log_g
    last_close = p.groupby(id_col)["close"].transform("last")
    p["adj_close"] = last_close / np.exp(later)

    suspects = p.loc[~first & (p["ret"].abs() > max_abs_return), [id_col, "date", "prev_close", "close", "ret"]]
    return p.reset_index(drop=True), suspects.reset_index(drop=True)
