"""Walk-forward model tests: the purge, out-of-sample scoring, rank inputs, ridge algebra."""
import numpy as np
import pandas as pd
import pytest

from imvf.research.features import FEATURES
from imvf.research.models import (RANK_COLS, Window, assert_purged, assert_scores_out_of_sample,
                                  cross_sectional_ranks, make_window, ridge_closed_form, run_split,
                                  split_masks, window_record)

SESSIONS = pd.DatetimeIndex(pd.bdate_range("2014-01-01", "2019-12-31"))


@pytest.mark.parametrize("h", [5, 20, 60])
@pytest.mark.parametrize("year", [2016, 2017, 2019])
def test_purge_no_label_exit_reaches_next_block(h, year):
    w = make_window(SESSIONS, year, h)
    idx = np.arange(len(SESSIONS))
    m = split_masks(idx, w)
    exit_idx = idx + 1 + h
    # training labels end before the first validation session; validation labels before the test year
    assert exit_idx[m["train"]].max() == w.val_first - 1
    assert exit_idx[m["val"]].max() == w.test_first - 1
    # the purge is tight: the next signal session would leak
    assert w.train_last + 1 + 1 + h == w.val_first
    assert w.val_last_kept + 1 + 1 + h == w.test_first
    # test year = the calendar year exactly; validation = the 126 sessions just before it
    assert (SESSIONS[m["test"]].year == year).all() and m["test"].sum() == (SESSIONS.year == year).sum()
    assert w.val_block_last - w.val_first + 1 == 126 and w.val_block_last == w.test_first - 1
    assert SESSIONS[m["val"]].min() == SESSIONS[w.val_first]
    rec = window_record(w, SESSIONS, {})
    assert pd.Timestamp(rec["train_last_label_exit"]) < pd.Timestamp(rec["val_first"])
    assert pd.Timestamp(rec["val_last_label_exit"]) < pd.Timestamp(rec["test_first"])


def test_purge_assertion_catches_a_leaking_mask():
    h = 20
    w = make_window(SESSIONS, 2017, h)
    idx = np.arange(len(SESSIONS))
    m = split_masks(idx, w)
    leaky = dict(m)
    leaky["train"] = m["train"].copy()
    leaky["train"][w.train_last + 1] = True          # its label exits on the first validation session
    with pytest.raises(AssertionError):
        assert_purged(idx, leaky, w)
    leaky = dict(m)
    leaky["val"] = m["val"].copy()
    leaky["val"][w.val_last_kept + 1] = True         # its label exits on the first test session
    with pytest.raises(AssertionError):
        assert_purged(idx, leaky, w)


def test_ranks_are_per_day_in_unit_interval_and_keep_nan():
    df = pd.DataFrame({"date": ["d1"] * 4 + ["d2"] * 3, "x": [3.0, 1.0, np.nan, 1.0, 5.0, 6.0, 7.0]})
    r = cross_sectional_ranks(df, ["x"])["r_x"].to_numpy()
    np.testing.assert_allclose(r[:2], [1.0, 1.5 / 3])
    assert np.isnan(r[2]) and r[3] == 1.5 / 3
    np.testing.assert_allclose(r[4:], [1 / 3, 2 / 3, 1.0])


def test_ridge_closed_form_matches_lstsq_and_fills_nan():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(500, 3))
    y = 0.2 + X @ np.array([0.5, -1.0, 0.0]) + rng.normal(0, 0.1, 500)
    fit = ridge_closed_form(X, y, 0.0)
    A = np.c_[np.ones(500), X]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    np.testing.assert_allclose([fit.intercept, *fit.coef], coef, atol=1e-10)
    Xn = X.copy()
    Xn[0, 1] = np.nan
    assert np.isclose(fit.predict(Xn[:1])[0], fit.intercept + fit.coef @ np.array([X[0, 0], 0.5, X[0, 2]]))


def synthetic_panel(n_stocks=120, seed=0):
    """Daily panel on SESSIONS; fwd_20 depends weakly on one feature so models have something to fit."""
    rng = np.random.default_rng(seed)
    n = len(SESSIONS)
    rows = []
    for k in range(n_stocks):
        f = rng.normal(size=(n, len(FEATURES)))
        y = 0.05 * f[:, 0] + rng.normal(size=n)
        rows.append(pd.DataFrame(f, columns=FEATURES).assign(stock_id=f"S{k}", date=SESSIONS, fwd_20=y))
    df = pd.concat(rows, ignore_index=True)
    df.loc[df["date"] > SESSIONS[-22], "fwd_20"] = np.nan          # labels past the end are missing
    df = df.join(cross_sectional_ranks(df, FEATURES))
    df["target"] = df.groupby("date")["fwd_20"].rank(pct=True)
    return df


def test_out_of_sample_scores_never_come_from_a_model_that_saw_the_date():
    df = synthetic_panel()
    sessions = pd.DatetimeIndex(sorted(df["date"].unique()))
    row_idx = sessions.get_indexer(df["date"])
    small = {"objective": "regression", "metric": "l2", "num_leaves": 4, "min_data_in_leaf": 50,
             "learning_rate": 0.1, "seed": 7, "deterministic": True, "num_threads": 1,
             "force_col_wise": True, "verbose": -1}
    parts, windows = [], []
    for year in (2017, 2018):
        w = make_window(sessions, year, 20)
        res = run_split(df, row_idx, w, "fwd_20", "target", lgbm_params=small, max_rounds=20, early_stop=5)
        rows = df.iloc[res["test_pos"]][["date", "stock_id"]].assign(test_year=year)
        assert len(rows) == (df["date"].dt.year == year).sum()     # every test-year row scored once
        assert np.isfinite(res["score_lgbm"]).all() and np.isfinite(res["score_ridge"]).all()
        parts.append(rows)
        windows.append(window_record(w, sessions, {}))
    scores = pd.concat(parts)
    wdf = pd.DataFrame(windows)
    assert_scores_out_of_sample(scores, wdf)
    # a row attributed to the wrong (later) model must be caught
    bad = scores.copy()
    bad.loc[bad.index[0], "test_year"] = 2018
    with pytest.raises(AssertionError):
        assert_scores_out_of_sample(bad, wdf)
    # a model whose validation block overlapped its test rows must be caught
    wbad = wdf.copy()
    wbad.loc[wbad["test_year"] == 2018, "val_block_last"] = "2018-03-01"
    with pytest.raises(AssertionError):
        assert_scores_out_of_sample(scores, wbad)


def test_window_requires_history():
    with pytest.raises(ValueError):
        make_window(SESSIONS, 2014, 60)
    assert isinstance(make_window(SESSIONS, 2015, 60), Window)
    assert RANK_COLS == [f"r_{f}" for f in FEATURES]
