"""Leakage tests: features at day t must not change when later data changes; labels use exactly t+1..t+1+h."""
import numpy as np
import pandas as pd

from imvf.research.features import FEATURES, compute_features
from imvf.research.labels import forward_returns
from imvf.research.metrics import block_bootstrap_ci, daily_ic


def synthetic_prices(n_days=400, n_stocks=5, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=n_days)
    rows = []
    for k in range(n_stocks):
        r = rng.normal(0, 0.02, n_days)
        px = 100 * np.exp(np.cumsum(r))
        rows.append(pd.DataFrame({"stock_id": f"S{k}", "date": days, "adj_close": px,
                                  "ret": np.r_[np.nan, px[1:] / px[:-1] - 1],
                                  "turnover_inr": rng.lognormal(17, 1, n_days)}))
    return pd.concat(rows, ignore_index=True)


def test_features_do_not_see_the_future():
    p = synthetic_prices()
    cut = p["date"].sort_values().unique()[300]
    full = compute_features(p)
    future_changed = p.copy()
    later = future_changed["date"] > cut
    future_changed.loc[later, ["adj_close", "turnover_inr"]] *= 3.0     # rewrite the future
    future_changed.loc[later, "ret"] = 0.5
    alt = compute_features(future_changed)
    a = full[full["date"] <= cut].set_index(["stock_id", "date"])[FEATURES]
    b = alt[alt["date"] <= cut].set_index(["stock_id", "date"])[FEATURES]
    pd.testing.assert_frame_equal(a, b)
    assert a.notna().any().all()        # the test compares real values, not only NaNs


def test_labels_use_exactly_t_plus_1_to_t_plus_1_plus_h():
    p = synthetic_prices(n_days=60, n_stocks=1)
    lab = forward_returns(p, horizons=(5,)).set_index("date")
    days = p["date"].to_numpy()
    t = pd.Timestamp(days[10])
    px = p.set_index("date")["adj_close"]
    assert np.isclose(lab.loc[t, "fwd_5"], px.iloc[16] / px.iloc[11] - 1)
    for k in [10, 17]:                  # signal day itself and the day after exit: no effect
        q = p.copy()
        q.loc[q["date"] == days[k], "adj_close"] *= 2
        assert np.isclose(forward_returns(q, horizons=(5,)).set_index("date").loc[t, "fwd_5"], lab.loc[t, "fwd_5"])


def test_label_end_purges_and_delisting_holds_cash():
    p = synthetic_prices(n_days=60, n_stocks=2)
    p = p[~((p["stock_id"] == "S1") & (p["date"] > p["date"].unique()[30]))]   # S1 stops after day 30
    days = p["date"].sort_values().unique()
    lab = forward_returns(p, horizons=(5,), label_end=days[40]).set_index(["stock_id", "date"])
    assert np.isnan(lab.loc[("S0", days[35]), "fwd_5"])      # exit day 41 > label_end: purged
    assert not np.isnan(lab.loc[("S0", days[34]), "fwd_5"])  # exit day 40: allowed
    s1 = p[p["stock_id"] == "S1"].set_index("date")["adj_close"]
    r = lab.loc[("S1", days[28])]
    assert np.isclose(r["fwd_5"], s1.iloc[30] / s1.iloc[29] - 1)   # held at last price after day 30
    assert bool(r["exit_after_last_trade_5"])


def test_ic_and_bootstrap_sanity():
    rng = np.random.default_rng(1)
    rows = []
    for d in pd.bdate_range("2016-01-01", periods=300):
        s = rng.normal(size=150)
        rows.append(pd.DataFrame({"date": d, "score": s, "y": 0.1 * s + rng.normal(size=150)}))
    df = pd.concat(rows)
    ic = daily_ic(df, "score", "y")
    est, lo, hi = block_bootstrap_ci(ic, block=20, n_boot=300)
    assert 0.05 < est < 0.15 and lo < est < hi
