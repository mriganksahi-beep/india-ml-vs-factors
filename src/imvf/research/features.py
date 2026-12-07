"""Canonical price-and-volume features. Every investigation uses these; none recomputes them.

Point in time: the value for (stock, day t) uses that stock's rows on or before
day t only. Windows count the stock's own trading days, so a window spans more
calendar time when a stock is suspended. A feature is missing (NaN) until the
stock has enough history (``min_periods``); nothing is back-filled.

    feature        definition (as of the close of day t)                         window (min obs)
    mom_12_1       adj_close[t-21] / adj_close[t-252] - 1   (12-1 momentum)          252 rows back
    rev_1m         adj_close[t] / adj_close[t-21] - 1        (sign: raw return)       21 rows back
    rev_1w         adj_close[t] / adj_close[t-5] - 1                                  5 rows back
    vol_60         std of daily adjusted returns, last 60 rows                        60 (50)
    max_ret_21     largest daily adjusted return, last 21 rows                        21 (18)
    illiq_60       log mean(|daily return| / traded value in Rs crore), last 60 rows  60 (50)
    adv_60         log median traded value (Rs), last 60 rows  (size/liquidity)        60 (50)
    adv_trend      log(median traded value last 20 / last 120 rows)                   120 (100)
    high_52w       adj_close[t] / max adj_close over last 252 rows                    252 (200)
    ma_200         adj_close[t] / mean adj_close over last 200 rows - 1               200 (180)

Baseline factors (investigation 2) are signed so that higher = expected higher return:
    momentum = mom_12_1, reversal = -rev_1m, low_vol = -vol_60, illiquidity = illiq_60.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["mom_12_1", "rev_1m", "rev_1w", "vol_60", "max_ret_21", "illiq_60", "adv_60",
            "adv_trend", "high_52w", "ma_200"]
BASELINES = {"momentum": ("mom_12_1", 1), "reversal": ("rev_1m", -1),
             "low_vol": ("vol_60", -1), "illiquidity": ("illiq_60", 1)}
CRORE = 1e7


def compute_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Features for every row of ``prices`` (stock_id, date, adj_close, ret, turnover_inr).

    Returns a frame indexed like ``prices`` sorted by (stock_id, date), with the
    keys and FEATURES columns. Uses only rows at or before each row's date.
    """
    need = {"stock_id", "date", "adj_close", "ret", "turnover_inr"}
    missing = need - set(prices.columns)
    if missing:
        raise ValueError(f"prices lacks {sorted(missing)}")
    p = prices.sort_values(["stock_id", "date"]).reset_index(drop=True)
    ac = p["adj_close"].astype("float64")
    r = p["ret"].astype("float64")
    tv = p["turnover_inr"].astype("float64")

    def lag(series, k):                     # value k rows earlier for the same stock
        return series.groupby(p["stock_id"], sort=False).shift(k)

    def roll(series, window, min_periods, how):
        rolled = series.groupby(p["stock_id"], sort=False).rolling(window, min_periods=min_periods)
        return getattr(rolled, how)().reset_index(level=0, drop=True).sort_index()

    out = p[["stock_id", "date"]].copy()
    out["mom_12_1"] = lag(ac, 21) / lag(ac, 252) - 1
    out["rev_1m"] = ac / lag(ac, 21) - 1
    out["rev_1w"] = ac / lag(ac, 5) - 1
    out["vol_60"] = roll(r, 60, 50, "std")
    out["max_ret_21"] = roll(r, 21, 18, "max")
    # Amihud: |return| per Rs crore traded; zero-value days carry no information and are skipped.
    amihud = (r.abs() / (tv / CRORE)).where(tv > 0)
    out["illiq_60"] = np.log(roll(amihud, 60, 50, "mean"))
    med60 = roll(tv, 60, 50, "median")
    out["adv_60"] = np.log(med60.where(med60 > 0))
    med20 = roll(tv, 20, 18, "median")
    med120 = roll(tv, 120, 100, "median")
    out["adv_trend"] = np.log((med20 / med120).where((med20 > 0) & (med120 > 0)))
    out["high_52w"] = ac / roll(ac, 252, 200, "max")
    out["ma_200"] = ac / roll(ac, 200, 180, "mean") - 1
    bad = np.isinf(out[FEATURES].to_numpy()).sum(axis=0)
    if bad.any():   # e.g. log of a zero Amihud mean for a stock with only zero returns
        print("features: set to NaN (infinite):", {f: int(b) for f, b in zip(FEATURES, bad) if b})
        out[FEATURES] = out[FEATURES].replace([np.inf, -np.inf], np.nan)
    return out
