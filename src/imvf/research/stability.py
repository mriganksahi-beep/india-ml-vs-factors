"""Investigation 6 (stability): calendar-year splits and the deflated Sharpe ratio.

Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014, "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality"):

    PSR(SR*) = Phi( (SR - SR*) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2) )

    SR   : the observed Sharpe ratio, PER PERIOD (not annualised), mean / std (ddof=0)
    T    : number of return observations
    g3   : skewness of the returns (biased / population estimator)
    g4   : kurtosis of the returns, NOT excess (a normal distribution has g4 = 3)
    SR*  : the benchmark Sharpe ratio, per period

    DSR  = PSR(SR0), SR0 = expected maximum Sharpe ratio across N independent trials:

    SR0 = sqrt(V) * ( (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)) )

    V     : cross-trial variance of the Sharpe estimates, in the SAME per-period units as SR
    gamma : Euler-Mascheroni constant

Every input is in per-period units; annualised Sharpe ratios must be divided by
sqrt(periods per year) (and their variance by periods per year) before use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """E[max SR] of n_trials independent trials whose Sharpe estimates have variance var_sharpe
    (and mean zero under the null). Same units as sqrt(var_sharpe). n_trials = 1 gives 0."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if var_sharpe < 0:
        raise ValueError("var_sharpe must be >= 0")
    if n_trials == 1:
        return 0.0
    z = ((1.0 - EULER_GAMMA) * stats.norm.ppf(1.0 - 1.0 / n_trials)
         + EULER_GAMMA * stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
    return float(np.sqrt(var_sharpe) * z)


def psr(sr: float, sr_star: float, t: int, skew: float, kurt: float) -> float:
    """Probabilistic Sharpe ratio: P(true SR > sr_star). sr, sr_star per period; kurt not excess."""
    if t < 2:
        raise ValueError("need at least 2 observations")
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    if denom_sq <= 0:
        raise ValueError(f"non-positive PSR variance term {denom_sq}")
    z = (sr - sr_star) * np.sqrt(t - 1) / np.sqrt(denom_sq)
    return float(stats.norm.cdf(z))


def sharpe_moments(x) -> dict:
    """Per-period Sharpe (mean / std, ddof=0), skewness (biased) and kurtosis (not excess).
    Raises on NaN rather than dropping."""
    x = np.asarray(x, dtype="float64")
    if np.isnan(x).any():
        raise ValueError("NaN in return series")
    if len(x) < 3:
        raise ValueError("need at least 3 observations")
    sd = x.std()
    return {"T": int(len(x)), "mean": float(x.mean()), "std": float(sd), "sr": float(x.mean() / sd),
            "skew": float(stats.skew(x, bias=True)), "kurt": float(stats.kurtosis(x, fisher=False, bias=True))}


def deflated_sharpe(x, n_trials: int, var_sharpe: float) -> dict:
    """DSR of a per-period return series x, against N trials with cross-trial Sharpe variance
    var_sharpe (per-period units). Also returns PSR against 0 and every input."""
    m = sharpe_moments(x)
    sr0 = expected_max_sharpe(n_trials, var_sharpe)
    return {**m, "N": int(n_trials), "var_sr": float(var_sharpe), "sr0": sr0,
            "psr_0": psr(m["sr"], 0.0, m["T"], m["skew"], m["kurt"]),
            "dsr": psr(m["sr"], sr0, m["T"], m["skew"], m["kurt"])}


def by_year(series: pd.Series, dates: pd.Series | pd.DatetimeIndex, years=None) -> dict[int, pd.Series]:
    """Split a series by the calendar year of its (signal) dates. Years with no observations
    are returned as empty series, not silently omitted."""
    s = pd.Series(np.asarray(series), index=pd.DatetimeIndex(dates))
    yrs = sorted(set(s.index.year)) if years is None else list(years)
    return {int(y): s[s.index.year == y] for y in yrs}


def bootstrap_mean_diff(a, b, block: int, n_boot: int, seed: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """mean(a) - mean(b), with a CI from independent circular block bootstraps of a and b
    (same block length, one generator). Raises on NaN."""
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError("NaN in input")
    for v in (a, b):
        if len(v) < 2 * block:
            raise ValueError(f"only {len(v)} observations for block length {block}")
    rng = np.random.default_rng(seed)

    def resample_mean(v):
        n = len(v)
        ext = np.concatenate([v, v[:block]])
        starts = rng.integers(0, n, int(np.ceil(n / block)))
        return np.concatenate([ext[s:s + block] for s in starts])[:n].mean()

    diffs = np.array([resample_mean(a) - resample_mean(b) for _ in range(n_boot)])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(a.mean() - b.mean()), float(lo), float(hi)
