"""Forward-return labels on the market-session calendar.

A score from the close of signal day t is traded at the close of the next
market session (t+1); the h-day label is

    adj_close[t+1+h] / adj_close[t+1] - 1      (market sessions, not stock rows)

Prices on sessions a stock did not trade are its last earlier price (stale, so a
suspension shows up as zero return until trading resumes). A stock that has
stopped trading for good keeps its last price: the position is cash at the last
traded price (docs/DATA.md, limitation 3); ``exit_after_last_trade_h`` marks
those labels so results can be re-run with a terminal penalty. A label whose
exit session is after ``label_end`` (the end of the data, or of the development
period) is NaN: never truncated, never filled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = (5, 20, 60)
ENTRY_LAG = 1


def forward_returns(prices: pd.DataFrame, horizons=HORIZONS, entry_lag: int = ENTRY_LAG,
                    label_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Labels for every (stock_id, date) row of ``prices`` (columns stock_id, date, adj_close).

    ``label_end``: last session whose price a label may use. Labels needing a later
    price are NaN. Default: the last session in ``prices``.
    """
    sessions = pd.DatetimeIndex(sorted(prices["date"].unique()))
    label_end = sessions[-1] if label_end is None else pd.Timestamp(label_end)
    wide = prices.pivot(index="date", columns="stock_id", values="adj_close").reindex(sessions)
    last_trade = prices.groupby("stock_id")["date"].max()
    filled = wide.ffill()                       # stale price on non-trading sessions; cash after the last trade
    pos = pd.Series(np.arange(len(sessions)), index=sessions)
    out = prices[["stock_id", "date"]].copy()
    row_pos = pos.reindex(out["date"]).to_numpy()
    col_idx = filled.columns.get_indexer(out["stock_id"])
    vals = filled.to_numpy(dtype="float64")
    end_pos = int(pos[pos.index <= label_end].iloc[-1])

    def price_at(k):
        """Filled price at session row_pos + k; NaN beyond label_end."""
        idx = row_pos + k
        ok = idx <= end_pos
        res = np.full(len(idx), np.nan)
        res[ok] = vals[idx[ok], col_idx[ok]]
        return res, idx

    entry, entry_idx = price_at(entry_lag)
    lt_pos = pos.reindex(last_trade.reindex(out["stock_id"]).to_numpy()).to_numpy()
    for h in horizons:
        exit_, exit_idx = price_at(entry_lag + h)
        out[f"fwd_{h}"] = exit_ / entry - 1
        out[f"exit_after_last_trade_{h}"] = (exit_idx > lt_pos) & np.isfinite(out[f"fwd_{h}"].to_numpy())
    out["entry_after_last_trade"] = entry_idx > lt_pos
    return out
