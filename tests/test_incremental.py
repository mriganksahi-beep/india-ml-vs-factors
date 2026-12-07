"""Residualisation tests: algebra, same-day isolation, fill accounting, no silent drops."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from imvf.research.incremental import residualize_daily


def _frame(n_days=3, n=150, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for k, d in enumerate(pd.bdate_range("2020-01-01", periods=n_days)):
        a, b = rng.normal(size=n), rng.normal(size=n)
        parts.append(pd.DataFrame({"date": d, "stock_id": [f"S{i}" for i in range(n)], "a": a, "b": b,
                                   "s": 2 * a - b + rng.normal(size=n)}))
    return pd.concat(parts, ignore_index=True)


def test_residual_matches_independent_lstsq_and_is_orthogonal():
    df = _frame()
    res, daily = residualize_daily(df, ["s"], ["a", "b"])
    for d, g in df.groupby("date"):
        n = len(g)
        y = rankdata(g["s"]) / n
        X = np.column_stack([np.ones(n), rankdata(g["a"]) / n, rankdata(g["b"]) / n])
        beta = np.linalg.solve(X.T @ X, X.T @ y)          # normal equations: a different route
        e = y - X @ beta
        np.testing.assert_allclose(res.loc[g.index, "res_s"], e, atol=1e-10)
        np.testing.assert_allclose(X.T @ res.loc[g.index, "res_s"].to_numpy(), 0, atol=1e-9)
        r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
        assert daily.set_index("date").loc[d, "r2_s"] == pytest.approx(r2)


def test_a_day_depends_only_on_its_own_cross_section():
    df = _frame()
    res, _ = residualize_daily(df, ["s"], ["a", "b"])
    d0 = df["date"].min()
    other = df["date"] != d0
    df2 = df.copy()
    df2.loc[other, ["a", "b", "s"]] = df2.loc[other, ["a", "b", "s"]].to_numpy()[::-1] * 7.0
    res2, _ = residualize_daily(df2, ["s"], ["a", "b"])
    np.testing.assert_array_equal(res.loc[~other, "res_s"], res2.loc[~other, "res_s"])
    assert not np.allclose(res.loc[other, "res_s"], res2.loc[other, "res_s"])


def test_missing_controls_filled_and_counted_missing_score_raises():
    df = _frame(n_days=1)
    df.loc[:9, "a"] = np.nan
    df.loc[5:14, "b"] = np.nan
    res, daily = residualize_daily(df, ["s"], ["a", "b"])
    assert daily["n_filled"].iloc[0] == 20 and daily["n_rows_any_filled"].iloc[0] == 15
    assert res["res_s"].notna().all()
    df.loc[0, "s"] = np.nan
    with pytest.raises(ValueError):
        residualize_daily(df, ["s"], ["a", "b"])


def test_score_equal_to_control_has_zero_residual():
    df = _frame(n_days=2)
    df["s"] = df["a"] * 3 + 1                # same ranks as a control
    res, daily = residualize_daily(df, ["s"], ["a", "b"])
    np.testing.assert_allclose(res["res_s"], 0, atol=1e-10)
    np.testing.assert_allclose(daily["r2_s"], 1)


def test_degree_three_matches_independent_cubic_design():
    df = _frame(n_days=2)
    df.loc[:4, "a"] = np.nan                                   # filled with 0.5 before taking powers
    df["s"] = (df["a"].fillna(0) - 0.2) ** 2 + 0.1 * df["b"]   # U-shaped in a
    lin, d1 = residualize_daily(df, ["s"], ["a", "b"], degree=1)
    cub, d3 = residualize_daily(df, ["s"], ["a", "b"], degree=3)
    for d, g in df.groupby("date"):
        n = len(g)
        y = rankdata(g["s"]) / n
        ra = np.where(g["a"].isna(), 0.5, rankdata(g["a"].fillna(np.inf)) / g["a"].notna().sum())
        rb = rankdata(g["b"]) / n
        X = np.column_stack([np.ones(n), ra, rb, ra ** 2, rb ** 2, ra ** 3, rb ** 3])
        e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        np.testing.assert_allclose(cub.loc[g.index, "res_s"], e, atol=1e-10)
    assert (d3["r2_s"] > d1["r2_s"] + 0.2).all()               # the U-shape is captured only by the powers


def test_raw_score_linear_in_control_ranks_has_zero_residual_ranked_does_not():
    df = _frame(n_days=2)
    ra = df.groupby("date")["a"].rank(pct=True)
    rb = df.groupby("date")["b"].rank(pct=True)
    df["s"] = 2 * ra - rb                          # exactly linear in the control ranks (like ridge)
    raw, draw = residualize_daily(df, ["s"], ["a", "b"], rank_scores=False)
    rk, drk = residualize_daily(df, ["s"], ["a", "b"])
    np.testing.assert_allclose(raw["res_s"], 0, atol=1e-10)
    assert (drk["r2_s"] < 0.999).all() and rk["res_s"].abs().max() > 1e-3


def test_small_days_left_nan_not_dropped():
    df = _frame(n_days=2, n=150)
    df = df[~((df["date"] == df["date"].min()) & (df.index % 150 >= 50))]   # first day: 50 rows
    res, daily = residualize_daily(df, ["s"], ["a", "b"], min_rows=100)
    assert len(res) == len(df)
    assert res.loc[df["date"] == df["date"].min(), "res_s"].isna().all()
    assert daily["r2_s"].isna().sum() == 1
