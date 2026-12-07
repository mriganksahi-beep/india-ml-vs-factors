"""Information coefficient and its uncertainty.

daily_ic: Spearman rank correlation, across the stocks in the universe on each
signal day, between a score and a forward return. Days with fewer than
``min_names`` valid pairs are dropped and counted.

block_bootstrap_ci: overlapping 20-day labels make daily ICs strongly
autocorrelated, so an ordinary bootstrap (or t-statistic) overstates precision.
A circular block bootstrap resamples blocks of consecutive days (default 60
sessions, three times the headline horizon).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BLOCK = 60
N_BOOT = 2000
SEED = 20261207


def daily_ic(df: pd.DataFrame, score: str, label: str, min_names: int = 100,
             verbose: bool = True) -> pd.Series:
    d = df[["date", score, label]].dropna()
    ranks = d.groupby("date")[[score, label]].rank()
    d = d.assign(rs=ranks[score], rl=ranks[label])
    n = d.groupby("date").size()
    ic = d.groupby("date").apply(lambda x: np.corrcoef(x["rs"], x["rl"])[0, 1], include_groups=False)
    keep = n >= min_names
    if verbose and (~keep).any():
        print(f"daily_ic({score}, {label}): dropped {int((~keep).sum())} of {len(keep)} days "
              f"with fewer than {min_names} names")
    return ic[keep].rename(f"ic_{score}_{label}")


def block_bootstrap_ci(x: pd.Series | np.ndarray, stat=np.mean, block: int = BLOCK, n_boot: int = N_BOOT,
                       seed: int = SEED, alpha: float = 0.05) -> tuple[float, float, float]:
    """(point estimate, lower, upper) by circular block bootstrap over consecutive observations."""
    v = np.asarray(pd.Series(x).dropna(), dtype="float64")
    n = len(v)
    if n < 2 * block:
        raise ValueError(f"only {n} observations for block length {block}")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    ext = np.concatenate([v, v[:block]])
    stats = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        sample = np.concatenate([ext[s:s + block] for s in starts])[:n]
        stats[b] = stat(sample)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(stat(v)), float(lo), float(hi)


def summarize_ic(ic: pd.Series, block: int = BLOCK) -> dict:
    est, lo, hi = block_bootstrap_ci(ic, block=block)
    return {"mean_ic": est, "ci_low": lo, "ci_high": hi, "days": int(ic.notna().sum()),
            "ic_std": float(ic.std()), "share_positive": float((ic > 0).mean())}
