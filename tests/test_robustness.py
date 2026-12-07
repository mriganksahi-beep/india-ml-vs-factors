"""Robustness helpers: paired differences on identical days, year exclusion, offset stacking, fixed rounds."""
import numpy as np
import pandas as pd
import pytest

from imvf.research.features import FEATURES
from imvf.research.models import make_window, split_masks
from imvf.research.robustness import (distinct_per_day, drop_years, fit_lgbm_fixed_rounds, offset_average,
                                      offset_stack, paired_difference)


def _series(dates, seed):
    return pd.Series(np.random.default_rng(seed).normal(size=len(dates)), index=pd.DatetimeIndex(dates))


def test_paired_difference_aligns_by_date_not_position():
    d = pd.bdate_range("2020-01-01", periods=5)
    a, b = _series(d, 0), _series(d, 1)
    out = paired_difference(a, b[::-1])                    # b in reverse order: must still align by date
    np.testing.assert_allclose(out.to_numpy(), (a - b).to_numpy())


def test_paired_difference_refuses_different_day_sets_and_nan():
    d = pd.bdate_range("2020-01-01", periods=5)
    a, b = _series(d, 0), _series(d[:-1], 1)
    with pytest.raises(ValueError, match="day sets differ"):
        paired_difference(a, b)
    b2 = _series(d, 1)
    b2.iloc[2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        paired_difference(a, b2)


def test_drop_years_counts_removed_rows():
    d = pd.bdate_range("2017-12-25", "2020-01-10")
    s = _series(d, 0)
    kept, n = drop_years(s, (2018, 2019))
    assert n == int(d.year.isin([2018, 2019]).sum())
    assert not kept.index.year.isin([2018, 2019]).any()
    assert len(kept) + n == len(s)
    df = pd.DataFrame({"date": d, "x": 1.0})
    kept_df, n_df = drop_years(df, (2018, 2019), date_col="date")
    assert n_df == n and len(kept_df) == len(kept)


def test_offset_stack_aligns_period_k_and_keeps_k_after_dropping():
    rows = []
    for off in range(3):
        for k in range(4 - (off == 2)):                      # offset 2 has one period fewer
            rows.append({"offset": off, "date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=off + 28 * k),
                         "v": 10 * k + off})
    pr = pd.DataFrame(rows)
    wide = offset_stack(pr, "v")
    assert wide.shape == (4, 3)
    assert np.isnan(wide.loc[3, 2])
    avg, cnt = offset_average(pr, "v")
    assert avg.loc[0] == pytest.approx(1.0) and cnt.loc[3] == 2 and avg.loc[3] == pytest.approx(30.5)
    # drop period k=1 of offset 0 only: with k precomputed, later periods must stay aligned
    pr["k"] = pr.groupby("offset").cumcount()
    sub = pr[~((pr["offset"] == 0) & (pr["k"] == 1))]
    avg2, cnt2 = offset_average(sub, "v")
    assert cnt2.loc[1] == 2 and avg2.loc[2] == pytest.approx(21.0)


def test_fixed_rounds_builds_exact_tree_count_and_is_deterministic():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(3000, len(FEATURES)))
    y = X[:, 0] + 0.1 * rng.normal(size=3000)
    params = {"objective": "regression", "learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 50,
              "seed": 7, "deterministic": True, "num_threads": 1, "force_col_wise": True, "verbose": -1}
    b1 = fit_lgbm_fixed_rounds(X, y, 22, params)
    b2 = fit_lgbm_fixed_rounds(X, y, 22, params)
    assert b1.num_trees() == 22
    np.testing.assert_array_equal(b1.predict(X[:50]), b2.predict(X[:50]))
    with pytest.raises(ValueError):
        fit_lgbm_fixed_rounds(X, y, 0, params)


def test_val_len_252_window_keeps_purge_and_ends_before_test_year():
    sessions = pd.bdate_range("2014-01-01", "2023-12-29")
    idx = np.arange(len(sessions))
    for year in range(2016, 2024):
        w = make_window(sessions, year, 20, val_len=252)
        assert w.val_first == w.test_first - 252
        m = split_masks(idx, w)                              # asserts the purge internally
        exit_idx = idx + 1 + 20
        assert exit_idx[m["train"]].max() < w.val_first
        assert exit_idx[m["val"]].max() < w.test_first
        assert sessions[w.val_block_last].year == year - 1


def test_distinct_per_day_raises_on_nan():
    df = pd.DataFrame({"date": pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-02"] * 2), "s": [1, 1, 2, 3, 3.0]})
    assert distinct_per_day(df, "s").tolist() == [2, 1]
    df.loc[0, "s"] = np.nan
    with pytest.raises(ValueError):
        distinct_per_day(df, "s")
