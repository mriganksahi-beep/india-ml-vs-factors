"""Portfolio construction tests: deciles, calendar, drifted-weight turnover, costs, metrics."""
import numpy as np
import pandas as pd
import pytest

from imvf.research.costs import cost_per_side
from imvf.research.features import BASELINES
from imvf.research.portfolios import (PERIODS_PER_YEAR, BucketLookup, assign_deciles, blend_signal,
                                      break_even, max_drawdown, performance, rebalance_dates,
                                      sharpe_stat, simulate_book)


def const_bucket(b):
    return lambda date, ids: np.array([b] * len(ids), dtype=object)


def test_deciles_equal_size_and_ordered():
    v = pd.Series(np.random.default_rng(0).normal(size=503))
    v.iloc[[3, 7]] = np.nan
    d = assign_deciles(v)
    assert d.isna().sum() == 2 and d.iloc[3] != d.iloc[3]
    sizes = d.value_counts()
    assert sizes.max() - sizes.min() <= 1 and set(sizes.index) == set(range(1, 11))
    assert d[v.idxmax()] == 10 and d[v.idxmin()] == 1
    # monotone: every decile-10 value >= every decile-9 value
    assert v[d == 10].min() >= v[d == 9].max()


def test_deciles_ties_broken_by_row_order():
    v = pd.Series([1.0] * 20)
    d = assign_deciles(v)
    assert d.tolist() == [q for q in range(1, 11) for _ in range(2)]


def test_rebalance_dates_step_and_offset():
    s = pd.bdate_range("2015-12-01", "2016-12-31")
    d0 = rebalance_dates(s, "2016-01-01", "2016-12-31", 0)
    d3 = rebalance_dates(s, "2016-01-01", "2016-12-31", 3)
    first = s[s >= "2016-01-01"]
    assert d0[0] == first[0] and d3[0] == first[3]
    assert (np.diff(first.get_indexer(d0)) == 20).all()


def test_simulate_turnover_with_drift_and_costs():
    t = pd.bdate_range("2020-01-01", periods=3)
    p = [{"date": t[0], "trade_date": t[1], "returns": pd.Series({"A": 0.10, "B": -0.10})},
         {"date": t[1], "trade_date": t[2], "returns": pd.Series({"A": 0.0, "C": 0.0})}]
    out = simulate_book(p, const_bucket("mid"))
    # period 0: build from cash, buy 100% -> one-sided turnover 0.5, cost = 1.0 * rate
    assert out.loc[0, "turnover"] == pytest.approx(0.5)
    assert out.loc[0, "cost_base"] == pytest.approx(cost_per_side("mid", "base"))
    assert out.loc[0, "gross"] == pytest.approx(0.0)
    # drift: A 0.5*1.1 = 0.55, B 0.5*0.9 = 0.45 (R = 0). New: A 0.5, C 0.5.
    # |dw|: A 0.05, B 0.45, C 0.5 -> sum 1.0, turnover 0.5
    assert out.loc[1, "turnover"] == pytest.approx(0.5)
    assert out.loc[1, "cost_double"] == pytest.approx(1.0 * cost_per_side("mid", "double"))


def test_simulate_no_trade_when_drift_is_zero():
    t = pd.bdate_range("2020-01-01", periods=3)
    r = pd.Series({"A": 0.05, "B": 0.05, "C": 0.05})
    out = simulate_book([{"date": t[0], "trade_date": t[1], "returns": r},
                         {"date": t[1], "trade_date": t[2], "returns": r}], const_bucket("low"))
    assert out.loc[1, "turnover"] == pytest.approx(0.0) and out.loc[1, "cost_base"] == pytest.approx(0.0)


def test_simulate_raises_on_missing_return():
    t = pd.bdate_range("2020-01-01", periods=2)
    with pytest.raises(ValueError):
        simulate_book([{"date": t[0], "trade_date": t[1], "returns": pd.Series({"A": np.nan})}],
                      const_bucket("low"))


def test_bucket_lookup_point_in_time_fallbacks():
    d = pd.bdate_range("2020-01-01", periods=3)
    panel = pd.DataFrame({"date": [d[0], d[0], d[1], d[2]], "stock_id": ["A", "B", "A", "A"],
                          "liq_bucket": pd.Categorical(["high", "mid", "high", "low"],
                                                       categories=["low", "mid", "high"], ordered=True)})
    bl = BucketLookup.from_panel(panel)
    # B on d[1]: not in panel -> last earlier bucket (mid); Z never seen -> low; A on d[0] uses d[0], not later
    assert bl(d[1], ["A", "B", "Z"]).tolist() == ["high", "mid", "low"]
    assert bl(d[0], ["A"]).tolist() == ["high"]
    assert bl.counts == {"exact": 2, "last_known": 1, "default_low": 1}


def test_metrics():
    x = np.array([0.1, -0.5, 0.2, 0.1])
    assert max_drawdown(x) == pytest.approx(-0.5)
    assert max_drawdown([0.1, 0.1]) == 0.0
    perf = performance(x)
    assert perf["ann_return"] == pytest.approx(x.mean() * PERIODS_PER_YEAR)
    assert perf["sharpe"] == pytest.approx(x.mean() / x.std() * np.sqrt(252 / 20))
    assert sharpe_stat(x) == pytest.approx(perf["sharpe"])
    assert perf["hit_rate"] == 0.75


def test_break_even_zeroes_net_mean():
    be = break_even(0.004, 0.002, 0.8)
    assert 0.004 - be["breakeven_multiple_of_base"] * 0.002 == pytest.approx(0)
    assert 0.004 - be["breakeven_pct_per_side"] / 100 * 0.8 == pytest.approx(0)


def test_blend_uses_only_same_day_cross_section():
    rng = np.random.default_rng(1)
    d = pd.bdate_range("2020-01-01", periods=2)
    cols = [f for f, _ in BASELINES.values()]
    panel = pd.DataFrame({"date": np.repeat(d, 30), "stock_id": list(range(30)) * 2,
                          **{c: rng.normal(size=60) for c in cols}})
    b = blend_signal(panel)
    alt = panel.copy()
    alt.loc[alt["date"] == d[1], cols] *= 7.0            # change the other day only
    assert np.allclose(b[panel["date"] == d[0]], blend_signal(alt)[panel["date"] == d[0]])
    # hand value for row 0
    zs = []
    for name, (f, sign) in BASELINES.items():
        x = sign * panel.loc[panel["date"] == d[0], f]
        zs.append(np.clip((x.iloc[0] - x.mean()) / x.std(ddof=1), -3, 3))
    assert b.iloc[0] == pytest.approx(np.mean(zs))
