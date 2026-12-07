"""Walk-forward models for investigations 1 and 3: LightGBM vs ridge on the same rank inputs.

Pre-specified design (docs/RESEARCH_PROTOCOL.md, investigations 1 and 3):

Inputs   the 10 canonical FEATURES, each replaced on every signal day by its
         cross-sectional percentile rank in (0, 1] among that day's universe
         (pandas rank(pct=True), ties averaged; NaN stays NaN). LightGBM uses NaN
         natively; ridge fills NaN with 0.5 (the middle rank).
Target   the per-day percentile rank of fwd_h; rows with a NaN label are left out
         of training and validation only (they are still scored in the test year).

Session calendar: the sorted unique signal dates of the panel. Session index i
is a signal date's position in it; the h-day label of signal session i exits at
session i + 1 + h (imvf.research.labels: entry t+1, exit t+1+h).

Walk-forward, expanding window, for test year Y with first test session S:
    validation block  sessions [S - 126, S - 1]; a validation row is kept only if
                      its label exits at or before S - 1 (exit >= S is purged).
    training          signal sessions < S - 126; a training row is kept only if
                      its label exits at or before S - 127, i.e. before the first
                      validation session (exit >= S - 126 is purged).
    test              every universe row whose signal date is in calendar year Y.
So the model that scores year Y has seen no price after session S - 1 (as_of).
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from imvf.research.features import FEATURES
from imvf.research.metrics import daily_ic

VAL_SESSIONS = 126
ENTRY_LAG = 1                      # must match imvf.research.labels.ENTRY_LAG
TEST_YEARS = tuple(range(2016, 2024))
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
RIDGE_FILL = 0.5
LGBM_PARAMS = {
    "objective": "regression", "metric": "l2", "learning_rate": 0.05, "num_leaves": 31,
    "min_data_in_leaf": 500, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
    "lambda_l2": 1.0, "seed": 7, "deterministic": True, "num_threads": 1,
    # Not a tuning choice: LightGBM's docs ask for a fixed histogram layout with deterministic=True,
    # otherwise it picks row/col-wise by timing, which can change float summation order between runs.
    "force_col_wise": True, "verbose": -1,
}
LGBM_MAX_ROUNDS = 2000
LGBM_EARLY_STOP = 100
RANK_COLS = [f"r_{f}" for f in FEATURES]


# ----------------------------------------------------------------------------- inputs
def cross_sectional_ranks(df: pd.DataFrame, cols: list[str], prefix: str = "r_") -> pd.DataFrame:
    """Per-date percentile rank in (0, 1] of each column among that date's rows; NaN stays NaN.

    Uses only rows sharing the same date, so it cannot carry information across time.
    """
    ranks = df.groupby("date")[cols].rank(pct=True, method="average")
    ranks.columns = [prefix + c for c in cols]
    return ranks.astype("float64")


# ----------------------------------------------------------------------------- windows
@dataclass(frozen=True)
class Window:
    """Session-index bounds of one walk-forward split (all bounds inclusive)."""
    test_year: int
    horizon: int
    train_first: int          # first training signal session
    train_last: int           # last training signal session allowed by the purge
    val_first: int            # first session of the validation block
    val_last_kept: int        # last validation signal session allowed by the purge
    val_block_last: int       # last session of the validation block (= test_first - 1)
    test_first: int
    test_last: int

    @property
    def as_of(self) -> int:
        """Last session whose price the model may have used (via a label exit)."""
        return self.val_block_last


def make_window(sessions: pd.DatetimeIndex, test_year: int, h: int, val_len: int = VAL_SESSIONS) -> Window:
    years = sessions.year
    in_year = np.flatnonzero(years == test_year)
    if len(in_year) == 0:
        raise ValueError(f"no sessions in test year {test_year}")
    s, e = int(in_year[0]), int(in_year[-1])
    val_first = s - val_len
    train_last = val_first - 1 - (ENTRY_LAG + h)      # exit = idx + 1 + h <= val_first - 1
    val_last_kept = s - 1 - (ENTRY_LAG + h)           # exit <= s - 1
    if train_last < 0 or val_last_kept < val_first:
        raise ValueError(f"not enough history for test year {test_year}, h={h}")
    return Window(test_year, h, 0, train_last, val_first, val_last_kept, s - 1, s, e)


def split_masks(row_idx: np.ndarray, w: Window) -> dict[str, np.ndarray]:
    """Boolean masks for train / validation / test from each row's signal session index.

    The purge is applied by explicit label-exit comparisons (not only via the
    precomputed bounds) and then asserted, so a bug in one shows up in the other.
    """
    exit_idx = row_idx + ENTRY_LAG + w.horizon
    train = (row_idx < w.val_first) & (exit_idx < w.val_first)
    val = (row_idx >= w.val_first) & (row_idx <= w.val_block_last) & (exit_idx < w.test_first)
    test = (row_idx >= w.test_first) & (row_idx <= w.test_last)
    assert_purged(row_idx, {"train": train, "val": val, "test": test}, w)
    return {"train": train, "val": val, "test": test}


def assert_purged(row_idx: np.ndarray, masks: dict[str, np.ndarray], w: Window) -> None:
    exit_idx = row_idx + ENTRY_LAG + w.horizon
    tr, va, te = masks["train"], masks["val"], masks["test"]
    if tr.any():
        assert exit_idx[tr].max() < w.val_first, "training label reaches the validation block"
        assert row_idx[tr].max() <= w.train_last
    if va.any():
        assert exit_idx[va].max() < w.test_first, "validation label reaches the test year"
        assert row_idx[va].min() >= w.val_first and row_idx[va].max() <= w.val_last_kept
    if te.any():
        assert row_idx[te].min() > w.val_block_last, "test row inside the validation block"
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()


def window_record(w: Window, sessions: pd.DatetimeIndex, n: dict[str, int]) -> dict:
    d = lambda i: sessions[i].date().isoformat()               # noqa: E731
    exit_d = lambda i: sessions[i + ENTRY_LAG + w.horizon].date().isoformat()  # noqa: E731
    return {"test_year": w.test_year, "horizon": w.horizon,
            "train_first": d(w.train_first), "train_last": d(w.train_last),
            "train_last_label_exit": exit_d(w.train_last),
            "val_first": d(w.val_first), "val_last_signal": d(w.val_last_kept),
            "val_last_label_exit": exit_d(w.val_last_kept), "val_block_last": d(w.val_block_last),
            "test_first": d(w.test_first), "test_last": d(w.test_last),
            "purge_sessions_train": w.val_first - 1 - w.train_last,
            "purge_sessions_val": w.val_block_last - w.val_last_kept, **n}


# ----------------------------------------------------------------------------- ridge
@dataclass
class RidgeFit:
    alpha: float
    intercept: float
    coef: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + np.where(np.isnan(X), RIDGE_FILL, X) @ self.coef


def ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> RidgeFit:
    """min ||y - b0 - X b||^2 + alpha ||b||^2 (intercept unpenalised); NaN inputs filled with 0.5."""
    Xf = np.where(np.isnan(X), RIDGE_FILL, X)
    xm, ym = Xf.mean(axis=0), y.mean()
    Xc = Xf - xm
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return RidgeFit(alpha, float(ym - xm @ beta), beta)


def fit_ridge(X_tr, y_tr, X_va, va_frame: pd.DataFrame, label: str, alphas=RIDGE_ALPHAS):
    """Pick alpha by mean daily Spearman IC on the validation rows only. Ties go to the first alpha."""
    table = []
    best = None
    for a in alphas:
        fit = ridge_closed_form(X_tr, y_tr, a)
        ic = daily_ic(va_frame.assign(_s=fit.predict(X_va)), "_s", label, verbose=False)
        table.append({"alpha": a, "val_mean_ic": float(ic.mean()), "val_days": int(len(ic))})
        if best is None or ic.mean() > best[1]:
            best = (fit, ic.mean())
    return best[0], table


# ----------------------------------------------------------------------------- lightgbm
def fit_lgbm(X_tr, y_tr, X_va, y_va, params=None, max_rounds=LGBM_MAX_ROUNDS, early_stop=LGBM_EARLY_STOP):
    params = dict(LGBM_PARAMS if params is None else params)
    dtr = lgb.Dataset(X_tr, label=y_tr, feature_name=FEATURES, free_raw_data=True)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=True)
    booster = lgb.train(params, dtr, num_boost_round=max_rounds, valid_sets=[dva], valid_names=["val"],
                        callbacks=[lgb.early_stopping(early_stop, first_metric_only=True, verbose=False)])
    return booster


# ----------------------------------------------------------------------------- one split
def run_split(frame: pd.DataFrame, row_idx: np.ndarray, w: Window, label: str, target: str,
              lgbm_params=None, max_rounds=LGBM_MAX_ROUNDS, early_stop=LGBM_EARLY_STOP):
    """Fit ridge and LightGBM for one (test year, horizon) and score the test rows.

    ``frame`` needs date, RANK_COLS, ``label`` (raw fwd_h, for the validation IC) and
    ``target`` (its per-day rank). Returns test-row positions, both scores, models, info.
    """
    masks = split_masks(row_idx, w)
    has_y = frame[target].notna().to_numpy()
    tr, va, te = masks["train"] & has_y, masks["val"] & has_y, masks["test"]
    X = frame[RANK_COLS].to_numpy(dtype="float64")
    y = frame[target].to_numpy(dtype="float64")
    for name, m in (("train", tr), ("val", va), ("test", te)):
        if not m.any():
            raise ValueError(f"empty {name} set for {w}")
    ridge, alpha_table = fit_ridge(X[tr], y[tr], X[va], frame.loc[va, ["date", label]], label)
    booster = fit_lgbm(X[tr], y[tr], X[va], y[va], lgbm_params, max_rounds, early_stop)
    test_pos = np.flatnonzero(te)
    out = {
        "test_pos": test_pos,
        "score_ridge": ridge.predict(X[te]),
        "score_lgbm": booster.predict(X[te], num_iteration=booster.best_iteration),
        "ridge": ridge, "alpha_table": alpha_table, "booster": booster,
        "n": {"n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
              "n_train_purged_or_unlabelled": int((row_idx < w.val_first).sum() - tr.sum()),
              "n_val_purged_or_unlabelled": int(((row_idx >= w.val_first) & (row_idx <= w.val_block_last)).sum()
                                                - va.sum()),
              "best_iteration": int(booster.best_iteration),
              "fill_share_train": dict(zip(FEATURES, np.isnan(X[tr]).mean(axis=0).round(5).tolist()))},
    }
    return out


def assert_scores_out_of_sample(scores: pd.DataFrame, windows: pd.DataFrame) -> None:
    """Every scored row's date is after the training and validation window of the model that scored it.

    ``scores``: date, test_year; ``windows``: test_year, horizon, train_last, val_block_last (ISO dates) per model.
    """
    if scores.duplicated(["date", "stock_id"]).any():
        raise AssertionError("a stock-day is scored more than once")
    if (scores["date"].dt.year != scores["test_year"]).any():
        raise AssertionError("a row is scored by a model for another year")
    for _, w in windows.iterrows():
        rows = scores[scores["test_year"] == w["test_year"]]
        if (rows["date"] <= pd.Timestamp(w["val_block_last"])).any():
            raise AssertionError(f"row scored by a model whose window covers its date: {dict(w)}")
        if (rows["date"] <= pd.Timestamp(w["train_last"])).any():
            raise AssertionError("row inside training window")


__all__ = ["FEATURES", "RANK_COLS", "TEST_YEARS", "Window", "make_window", "split_masks", "assert_purged",
           "cross_sectional_ranks", "ridge_closed_form", "fit_ridge", "fit_lgbm", "run_split",
           "window_record", "assert_scores_out_of_sample", "LGBM_PARAMS", "RIDGE_ALPHAS"]
