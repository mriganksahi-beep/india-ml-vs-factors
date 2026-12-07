"""Investigation 5 (tradability): decile portfolios at 20-day rebalancing, turnover and costs.

Timing (docs/RESEARCH_PROTOCOL.md, imvf.research.labels):
    rebalance (signal) date t_k  = every 20th market session from a start session
    trade / entry                = close of session t_k + 1
    exit                         = close of session t_k + 21  (= entry of period k+1)
so each holding's period return is exactly the panel label fwd_20 of (stock, t_k),
which already applies the stale-price and "cash at the last price" rules.

Portfolios are equal weight within the selected names. Weights between rebalances
drift with each name's realised period return:

    w_drift_i = w_i (1 + r_i) / (1 + R),   R = sum_i w_i r_i

At rebalance k the trade is w_new - w_drift(k-1) (names absent on one side have
weight 0). One-sided turnover = sum_i |w_new_i - w_drift_i| / 2. Cost (fraction of
portfolio value) = sum_i |w_new_i - w_drift_i| * cost_per_side(bucket_i, scenario),
charged in the period the trade happens (net = gross - cost; the second-order
term R * cost is ignored). The first period is a build from cash (turnover 0.5,
i.e. buying 100%). The final liquidation is not charged.

Liquidity bucket for costs: the stock's panel liq_bucket on the trade session
(t_k + 1); if the stock has no panel row that day (e.g. it left the index), its
last earlier panel bucket; if it has none at all, "low" (most expensive). Each
fallback is counted by BucketLookup.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from imvf.research.costs import SCENARIOS, cost_per_side
from imvf.research.features import BASELINES

STEP = 20                     # sessions between rebalances (= the label horizon)
HORIZON = 20
N_DECILES = 10
PERIODS_PER_YEAR = 252 / STEP
Z_CLIP = 3.0
BUCKET_CODES = {"low": 0, "mid": 1, "high": 2}
CODE_BUCKETS = {v: k for k, v in BUCKET_CODES.items()}


# ---------------------------------------------------------------- signals
def blend_signal(panel: pd.DataFrame) -> pd.Series:
    """Pre-specified blend (investigation 2): mean of the daily cross-sectional z-scores of the
    signed baselines (momentum, reversal, low_vol, illiquidity), z = (x - mean) / std(ddof=1)
    over that day's panel rows with a value, clipped at +/-3, averaging the available inputs;
    NaN if none is available. Uses only columns of the same row and that day's cross-section."""
    zs = []
    for name, (feat, sign) in BASELINES.items():
        x = sign * panel[feat]
        g = x.groupby(panel["date"])
        z = (x - g.transform("mean")) / g.transform("std")
        zs.append(z.clip(-Z_CLIP, Z_CLIP).rename(name))
    z = pd.concat(zs, axis=1)
    return z.mean(axis=1, skipna=True).where(z.notna().sum(axis=1) > 0).rename("blend")


# ---------------------------------------------------------------- calendar
def rebalance_dates(sessions: pd.DatetimeIndex, start, end, offset: int = 0,
                    step: int = STEP) -> pd.DatetimeIndex:
    """Every ``step``-th session in [start, end], starting at the (offset)-th session of the window."""
    s = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
    return s[offset::step]


def assign_deciles(values: pd.Series, n: int = N_DECILES) -> pd.Series:
    """Decile 1 (lowest signal) .. n (highest) within one cross-section.

    rank(method="first") then decile = ceil(rank * n / count): bucket sizes differ by at
    most one. NaN signals get NaN deciles (the caller counts them). Ties are broken by
    row order, so the caller sorts rows by stock_id first for determinism."""
    v = values.dropna()
    r = v.rank(method="first").to_numpy()
    d = np.ceil(r * n / len(v)).astype(int)
    return pd.Series(d, index=v.index).reindex(values.index)


# ---------------------------------------------------------------- costs
@dataclass
class BucketLookup:
    """Liquidity bucket of any stock on any session, as of that session (point in time)."""
    exact: pd.DataFrame
    filled: pd.DataFrame
    counts: dict = field(default_factory=lambda: {"exact": 0, "last_known": 0, "default_low": 0})

    @classmethod
    def from_panel(cls, panel: pd.DataFrame) -> "BucketLookup":
        codes = panel["liq_bucket"].astype(object).map(BUCKET_CODES).astype("float64")
        wide = pd.DataFrame({"date": panel["date"], "stock_id": panel["stock_id"], "c": codes}) \
            .pivot(index="date", columns="stock_id", values="c").sort_index()
        return cls(exact=wide, filled=wide.ffill())     # ffill: last earlier bucket, never a later one

    def __call__(self, date: pd.Timestamp, stock_ids) -> np.ndarray:
        ids = pd.Index(stock_ids)
        if len(ids) == 0:
            return np.array([], dtype=object)
        if date not in self.exact.index:
            raise KeyError(f"{date.date()} is not a panel session")
        ex = self.exact.loc[date].reindex(ids).to_numpy()
        fi = self.filled.loc[date].reindex(ids).to_numpy()
        out = np.where(np.isfinite(ex), ex, np.where(np.isfinite(fi), fi, BUCKET_CODES["low"]))
        self.counts["exact"] += int(np.isfinite(ex).sum())
        self.counts["last_known"] += int((~np.isfinite(ex) & np.isfinite(fi)).sum())
        self.counts["default_low"] += int((~np.isfinite(ex) & ~np.isfinite(fi)).sum())
        return np.array([CODE_BUCKETS[int(c)] for c in out], dtype=object)


# ---------------------------------------------------------------- simulation
def simulate_book(periods: list[dict], bucket_at) -> pd.DataFrame:
    """Run one equal-weight book through consecutive periods.

    periods: list of {"date": t_k, "trade_date": t_k+1, "returns": Series(stock_id -> fwd_20)}
             for the names held in period k, in order, with no gaps (contiguity is the
             caller's responsibility: exit of k = entry of k+1).
    bucket_at: callable(trade_date, stock_ids) -> bucket per id.
    Returns one row per period: n, gross, turnover, cost_<scenario>.
    """
    rows = []
    w_old = pd.Series(dtype="float64")
    for p in periods:
        r = p["returns"]
        if r.isna().any():
            raise ValueError(f"{p['date'].date()}: {int(r.isna().sum())} held names have no fwd_20")
        if r.index.has_duplicates:
            raise ValueError(f"{p['date'].date()}: duplicate holdings")
        n = len(r)
        if n == 0:
            raise ValueError(f"{p['date'].date()}: empty book")
        w_new = pd.Series(1.0 / n, index=r.index)
        delta = w_new.sub(w_old, fill_value=0.0)
        traded = delta[delta.abs() > 0]
        buckets = bucket_at(p["trade_date"], traded.index)
        row = {"date": p["date"], "trade_date": p["trade_date"], "n": n,
               "turnover": float(delta.abs().sum() / 2)}
        for sc in SCENARIOS:
            rates = np.array([cost_per_side(b, sc) for b in buckets], dtype="float64")
            row[f"cost_{sc}"] = float((traded.abs().to_numpy() * rates).sum())
        gross = float((w_new * r).sum())
        row["gross"] = gross
        rows.append(row)
        w_old = w_new * (1.0 + r) / (1.0 + gross)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- metrics
def sharpe_stat(x) -> float:
    """Annualised Sharpe of 20-day period returns, no risk-free rate, std with ddof=0 (as specified)."""
    x = np.asarray(x, dtype="float64")
    return float(x.mean() / x.std() * np.sqrt(PERIODS_PER_YEAR))


def max_drawdown(x) -> float:
    """Largest peak-to-trough fall of the compounded series prod(1 + x), starting from 1."""
    cum = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(x, dtype="float64"))])
    return float((cum / np.maximum.accumulate(cum) - 1.0).min())


def performance(x) -> dict:
    x = np.asarray(x, dtype="float64")
    if np.isnan(x).any():
        raise ValueError("NaN in a period-return series")
    return {"n_periods": len(x), "mean": float(x.mean()), "ann_return": float(x.mean() * PERIODS_PER_YEAR),
            "ann_vol": float(x.std() * np.sqrt(PERIODS_PER_YEAR)), "sharpe": sharpe_stat(x),
            "hit_rate": float((x > 0).mean()), "max_drawdown": max_drawdown(x)}


def break_even(gross_mean: float, base_cost_mean: float, traded_mean: float) -> dict:
    """Cost level at which the mean net return is zero (costs are linear in the scenario scale).

    multiple_of_base: k such that gross_mean - k * base_cost_mean = 0.
    pct_per_side:     a flat per-side cost c (all names) with gross_mean - c * traded_mean = 0,
                      traded_mean = mean of sum |dw| per period (= 2 x one-sided turnover)."""
    return {"breakeven_multiple_of_base": gross_mean / base_cost_mean if base_cost_mean > 0 else np.nan,
            "breakeven_pct_per_side": 100 * gross_mean / traded_mean if traded_mean > 0 else np.nan}
