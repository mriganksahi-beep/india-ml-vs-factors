"""Investigation 2 (incremental value): cross-sectional residualisation of a score on control signals.

Point in time: every operation here is done within one signal date. A row's residual
depends only on the rows sharing its date (the same-day cross-section), never on other
dates, and never on labels.

Procedure for one date d (``residualize_daily``):
  1. Y = percentile ranks (pandas rank(pct=True), ties averaged) of the score columns among
     date d's rows; X = percentile ranks of the control columns among the same rows.
  2. Missing control ranks are set to ``fill`` (0.5, the cross-sectional middle); the number
     filled is returned so the caller can report it. A missing score raises: nothing is dropped.
  3. OLS of each Y column on [1, X] (numpy lstsq). Residual = Y - [1, X] @ beta.
  4. R^2 = 1 - SS_res / SS_tot per score column (how much of the score rank the controls explain).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from imvf.research.models import cross_sectional_ranks

FILL = 0.5


def residualize_daily(df: pd.DataFrame, scores: list[str], controls: list[str], fill: float = FILL,
                      min_rows: int = 100, degree: int = 1,
                      rank_scores: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Residuals of each score's daily rank on the controls' daily ranks (with intercept), date by date.

    ``df``: one row per (date, stock); columns ``date``, ``scores`` and ``controls`` (raw, any sign).
    ``degree``: 1 = linear in the control ranks (the protocol's residual IC). k > 1 adds the powers
    rank**2 .. rank**k of every (filled) control rank: a diagnostic that also removes smooth
    univariate nonlinearity in the controls.
    ``rank_scores``: True (protocol) regresses the score's daily rank; False regresses the raw score
    (diagnostic: ranking the score is itself a nonlinear map, so a score that is exactly linear in
    the control ranks still leaves a small residual when ranked).
    Returns
      resid: frame aligned to ``df.index`` with columns ``res_<score>`` (NaN on dates with < min_rows rows)
      daily: one row per date: n_rows, n_filled (control cells filled), n_rows_any_filled, r2_<score>
    """
    if df[scores].isna().any().any():
        raise ValueError(f"missing score values: {df[scores].isna().sum().to_dict()}")
    y_rank = cross_sectional_ranks(df, scores, prefix="ry_") if rank_scores \
        else df[scores].astype("float64").rename(columns=lambda c: "ry_" + c)
    x_rank = cross_sectional_ranks(df, controls, prefix="rx_")
    filled = x_rank.isna().to_numpy()
    xr = x_rank.fillna(fill).to_numpy()
    yr = y_rank.to_numpy()

    resid = np.full((len(df), len(scores)), np.nan)
    rows = []
    for d, p in df.reset_index(drop=True).groupby("date", sort=True).indices.items():
        n = len(p)
        rec = {"date": d, "n_rows": n, "n_filled": int(filled[p].sum()),
               "n_rows_any_filled": int(filled[p].any(axis=1).sum())}
        if n < min_rows:
            rows.append(rec | {f"r2_{s}": np.nan for s in scores})
            continue
        X = np.column_stack([np.ones(n)] + [xr[p] ** k for k in range(1, degree + 1)])
        Y = yr[p]
        beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
        e = Y - X @ beta
        resid[p] = e
        ss_tot = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
        r2 = 1 - (e ** 2).sum(axis=0) / ss_tot
        rows.append(rec | {f"r2_{s}": float(v) for s, v in zip(scores, r2)})
    out = pd.DataFrame(resid, index=df.index, columns=[f"res_{s}" for s in scores])
    return out, pd.DataFrame(rows)


__all__ = ["FILL", "residualize_daily"]
