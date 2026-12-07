"""The research panel: universe, features, labels, split into development and a sealed holdout.

Universe on signal day t: a Nifty 500 member on day t (point-in-time membership)
with a traded price on day t. Rows outside the universe are kept in the feature
computation (history) but not in the panel.

Periods (docs/RESEARCH_PROTOCOL.md):
  dev      signal dates DEV_START..DEV_END; every label must end by DEV_END
           (labels reaching into the holdout are set to NaN: purged)
  holdout  signal dates >= HOLDOUT_START; opened only with final_run=True
"""
from __future__ import annotations

import pandas as pd

from imvf.config import load_config, repo_path
from imvf.data.membership import Membership
from imvf.research.features import FEATURES, compute_features
from imvf.research.labels import HORIZONS, forward_returns

DEV_START = pd.Timestamp("2014-01-01")
DEV_END = pd.Timestamp("2023-12-29")
HOLDOUT_START = pd.Timestamp("2024-01-01")
LIQ_BUCKETS = ["low", "mid", "high"]


def _paths():
    interim = repo_path(load_config()["paths"]["interim"])
    out = interim / "research"
    out.mkdir(parents=True, exist_ok=True)
    return interim, out


def build_panels(verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Compute features and labels from the adjusted prices and write both panels."""
    interim, out = _paths()
    prices = pd.read_parquet(interim / "prices.parquet",
                             columns=["date", "stock_id", "adj_close", "ret", "turnover_inr"])
    feats = compute_features(prices)
    spells = pd.read_csv(repo_path("data/reference/nifty500_membership.csv"), parse_dates=["start", "end"])
    spells = spells.rename(columns={"stock_id": "symbol"})
    m = Membership(spells, pd.Timestamp("2010-01-01"), prices["date"].max(), None)
    member = m.mask(feats[["stock_id", "date"]])
    panels = {}
    for period in ("dev", "holdout"):
        end = DEV_END if period == "dev" else None
        labels = forward_returns(prices, label_end=end)
        df = feats.merge(labels, on=["stock_id", "date"], how="left", validate="1:1")
        in_period = (df["date"] >= DEV_START) & (df["date"] <= DEV_END) if period == "dev" \
            else df["date"] >= HOLDOUT_START
        uni = df[in_period & member.to_numpy()].copy()
        # Liquidity tercile within each day's universe, from adv_60 (known at t).
        uni["liq_bucket"] = uni.groupby("date")["adv_60"].transform(
            lambda s: pd.qcut(s.rank(method="first"), 3, labels=LIQ_BUCKETS) if s.notna().sum() >= 3 else None)
        uni.to_parquet(out / f"panel_{period}.parquet", index=False)
        panels[period] = uni
        if verbose:
            print(f"{period}: {uni['date'].nunique()} signal days, {len(uni):,} stock-days, "
                  f"{uni['stock_id'].nunique()} stocks, {uni.groupby('date').size().median():.0f} per day (median)")
    return panels


def load_research_panel(period: str = "dev", final_run: bool = False) -> pd.DataFrame:
    """Load a panel. The holdout is sealed: it opens only with final_run=True."""
    if period not in ("dev", "holdout"):
        raise ValueError("period must be 'dev' or 'holdout'")
    if period == "holdout" and not final_run:
        raise PermissionError("the holdout (2024-) is sealed until the frozen final run "
                              "(docs/RESEARCH_PROTOCOL.md); pass final_run=True only for that run")
    _, out = _paths()
    df = pd.read_parquet(out / f"panel_{period}.parquet")
    if period == "dev" and (df["date"].max() > DEV_END):
        raise RuntimeError("development panel contains holdout dates")
    return df


__all__ = ["FEATURES", "HORIZONS", "build_panels", "load_research_panel", "DEV_START", "DEV_END",
           "HOLDOUT_START", "LIQ_BUCKETS"]
