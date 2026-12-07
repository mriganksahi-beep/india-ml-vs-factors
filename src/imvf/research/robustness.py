"""Investigation 7 (robustness): small helpers for scripts/run_robustness.py.

Nothing here touches dates beyond what the caller passes in: every function works on
already-computed daily ICs, period returns or training arrays. The point-in-time logic
(walk-forward windows, purge) lives in imvf.research.models and is reused unchanged.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from imvf.research.features import FEATURES
from imvf.research.models import LGBM_PARAMS


def paired_difference(a: pd.Series, b: pd.Series, name: str = "diff") -> pd.Series:
    """a - b on the identical set of dates. Raises if the two series do not cover the same dates.

    Daily IC series are indexed by date. A silent inner join would compare different days, so the
    caller must align the inputs first; any mismatch is an error, not something to drop quietly.
    """
    if a.index.has_duplicates or b.index.has_duplicates:
        raise ValueError("duplicate dates in an IC series")
    if not a.index.sort_values().equals(b.index.sort_values()):
        only_a = a.index.difference(b.index)
        only_b = b.index.difference(a.index)
        raise ValueError(f"day sets differ: {len(only_a)} only in a, {len(only_b)} only in b")
    if a.isna().any() or b.isna().any():
        raise ValueError("NaN in an IC series")
    return (a - b.reindex(a.index)).rename(name)


def drop_years(x: pd.Series | pd.DataFrame, years, date_col: str | None = None):
    """Rows whose (signal) date is NOT in ``years``, plus the number removed (for reporting).

    ``date_col`` None: the index is the date.
    """
    dates = pd.DatetimeIndex(x.index if date_col is None else x[date_col])
    keep = ~dates.year.isin(list(years))
    return x[keep], int((~keep).sum())


def offset_stack(pr: pd.DataFrame, value: str) -> pd.DataFrame:
    """Period returns of every start offset aligned by period number k (0, 1, ...).

    ``pr``: one row per (offset, date) with column ``value``. Period k of offset j is the k-th
    rebalance of that offset (rebalance session = first session + j + 20k), so the k-th periods of
    all offsets are staggered by one session and overlap in time. Returns a frame indexed by k,
    one column per offset (NaN where an offset has fewer periods).
    If ``pr`` already has a column ``k`` (assigned on the full sample before some periods were
    removed), it is used as is, so removing periods never re-aligns later periods across offsets.
    """
    pr = pr.sort_values(["offset", "date"]).copy()
    if "k" not in pr.columns:
        pr["k"] = pr.groupby("offset").cumcount()
    wide = pr.pivot(index="k", columns="offset", values=value)
    return wide


def offset_average(pr: pd.DataFrame, value: str) -> tuple[pd.Series, pd.Series]:
    """Mean across offsets of period k's value (the staggered 20-tranche book), and the count per k."""
    wide = offset_stack(pr, value)
    return wide.mean(axis=1), wide.notna().sum(axis=1)


def fit_lgbm_fixed_rounds(X_tr: np.ndarray, y_tr: np.ndarray, n_rounds: int, params: dict | None = None):
    """LightGBM with a fixed number of boosting rounds and no validation set (no early stopping).

    Same parameters as the pre-specified model (models.LGBM_PARAMS); only the stopping rule differs.
    """
    if n_rounds < 1:
        raise ValueError("n_rounds must be >= 1")
    params = dict(LGBM_PARAMS if params is None else params)
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURES, free_raw_data=True)
    booster = lgb.train(params, dtr, num_boost_round=n_rounds)
    if booster.num_trees() != n_rounds:
        raise AssertionError(f"expected {n_rounds} trees, got {booster.num_trees()}")
    return booster


def distinct_per_day(df: pd.DataFrame, col: str) -> pd.Series:
    """Number of distinct score values per date (NaN raises: scores must cover every row)."""
    if df[col].isna().any():
        raise ValueError(f"{col} has {int(df[col].isna().sum())} NaN rows")
    return df.groupby("date")[col].nunique()


__all__ = ["paired_difference", "drop_years", "offset_stack", "offset_average", "fit_lgbm_fixed_rounds",
           "distinct_per_day"]
