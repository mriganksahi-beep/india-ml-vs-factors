"""Tests for imvf.research.stability (deflated Sharpe ratio, year splits)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from imvf.research.stability import (EULER_GAMMA, bootstrap_mean_diff, by_year, deflated_sharpe,
                                     expected_max_sharpe, psr, sharpe_moments)


def test_dsr_published_worked_example():
    """Bailey & Lopez de Prado (2014), numerical example: N = 100 trials, annualised V[SR] = 1/2,
    T = 1,250 daily obs (5 years), annualised SR = 2.5, skew = -3, kurtosis = 10 -> DSR ~ 0.9004.

    Hand calculation (per day, 250 days/year):
      sqrt(V) = sqrt(0.5 / 250) = 0.0447214
      Z = 0.4227843 * Phi^-1(0.99) + 0.5772157 * Phi^-1(1 - 1/(100 e))
        = 0.4227843 * 2.3263479 + 0.5772157 * 2.6800...  = 2.5305...
      SR0 = 0.0447214 * 2.5305 = 0.11317 (1.789 annualised)
      SR  = 2.5 / sqrt(250) = 0.1581139
      z = (0.1581139 - 0.11317) * sqrt(1249) / sqrt(1 + 3 * 0.1581139 + 9/4 * 0.025) = 1.284
      DSR = Phi(1.284) = 0.9004
    """
    sr0 = expected_max_sharpe(100, 0.5 / 250)
    assert sr0 == pytest.approx(0.11317, abs=2e-5)
    z_hand = (1 - EULER_GAMMA) * 2.3263479 + EULER_GAMMA * stats.norm.ppf(1 - 1 / (100 * np.e))
    assert sr0 == pytest.approx(np.sqrt(0.002) * z_hand, rel=1e-6)
    dsr = psr(2.5 / np.sqrt(250), sr0, 1250, -3.0, 10.0)
    assert dsr == pytest.approx(0.9004, abs=5e-4)


def test_psr_basic_properties():
    assert psr(0.0, 0.0, 100, 0.0, 3.0) == pytest.approx(0.5)
    # normal returns: z = SR sqrt(T-1) / sqrt(1 + SR^2 / 2)
    sr, t = 0.1, 101
    assert psr(sr, 0.0, t, 0.0, 3.0) == pytest.approx(stats.norm.cdf(sr * 10 / np.sqrt(1 + 0.005)))
    # negative skew and fat tails lower PSR for a positive SR
    assert psr(0.2, 0.0, 100, -1.0, 6.0) < psr(0.2, 0.0, 100, 0.0, 3.0)


def test_expected_max_sharpe_properties():
    assert expected_max_sharpe(1, 1.0) == 0.0
    vals = [expected_max_sharpe(n, 1.0) for n in (2, 10, 100, 1000)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert expected_max_sharpe(100, 4.0) == pytest.approx(2 * expected_max_sharpe(100, 1.0))
    # close to the simulated mean max of N iid standard normals
    rng = np.random.default_rng(0)
    sim = rng.standard_normal((20000, 100)).max(axis=1).mean()
    assert expected_max_sharpe(100, 1.0) == pytest.approx(sim, abs=0.05)
    with pytest.raises(ValueError):
        expected_max_sharpe(0, 1.0)


def test_sharpe_moments_and_dsr_inputs():
    x = np.array([0.01, -0.02, 0.03, 0.00, 0.015, -0.005])
    m = sharpe_moments(x)
    mu, sd = x.mean(), np.sqrt(((x - x.mean()) ** 2).mean())
    assert m["sr"] == pytest.approx(mu / sd)
    assert m["skew"] == pytest.approx((((x - mu) / sd) ** 3).mean())
    assert m["kurt"] == pytest.approx((((x - mu) / sd) ** 4).mean())
    d = deflated_sharpe(x, 1, 0.1)
    assert d["sr0"] == 0.0 and d["dsr"] == pytest.approx(d["psr_0"])
    with pytest.raises(ValueError):
        sharpe_moments(np.array([0.1, np.nan, 0.2, 0.3]))


def test_by_year_keeps_empty_years():
    d = pd.to_datetime(["2016-03-01", "2016-07-01", "2018-01-02"])
    out = by_year(pd.Series([1.0, 2.0, 3.0]), d, years=[2016, 2017, 2018])
    assert list(out) == [2016, 2017, 2018]
    assert len(out[2017]) == 0 and out[2016].sum() == 3.0 and out[2018].iloc[0] == 3.0


def test_bootstrap_mean_diff():
    rng = np.random.default_rng(1)
    a, b = rng.normal(1.0, 1.0, 400), rng.normal(0.0, 1.0, 400)
    est, lo, hi = bootstrap_mean_diff(a, b, block=20, n_boot=500, seed=3)
    assert est == pytest.approx(a.mean() - b.mean())
    assert lo < est < hi and lo > 0.5
    with pytest.raises(ValueError):
        bootstrap_mean_diff(a[:30], b, block=20, n_boot=10, seed=3)
