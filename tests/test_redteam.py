"""Red-team regression checks on the built development panel and stored scores (skipped without data).

Independent of imvf.research.{labels,features}: plain per-stock arrays. Dev panel only; holdout never opened.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(os.environ.get("IMVF_DATA_ROOT", "/nonexistent")) / "interim"
PRICES, SCORES = ROOT / "prices.parquet", ROOT / "research" / "scores_dev.parquet"
pytestmark = pytest.mark.skipif(not PRICES.exists() or not (ROOT / "research" / "panel_dev.parquet").exists(),
                                reason="built data not available")
DEV_END = pd.Timestamp("2023-12-29")


@pytest.fixture(scope="module")
def data():
    from imvf.research.panel import load_research_panel
    px = pd.read_parquet(PRICES, columns=["date", "stock_id", "adj_close", "ret"]).sort_values(["stock_id", "date"])
    return px, load_research_panel("dev")


def test_adj_close_ratios_equal_point_in_time_returns(data):
    """adj_close[t]/adj_close[t-1]-1 == ret[t]: every adj_close ratio is a product of returns inside the window,
    so later corporate actions cannot enter a feature or label."""
    px, _ = data
    prev = px.groupby("stock_id")["adj_close"].shift(1).astype("float64")
    ok = prev.notna() & px["ret"].notna()
    err = (px["adj_close"].astype("float64")[ok] / prev[ok] - 1 - px["ret"].astype("float64")[ok]).abs()
    assert err.max() < 1e-5


def test_fwd20_independent_recompute(data):
    px, panel = data
    sessions = np.array(sorted(px["date"].unique()), dtype="datetime64[ns]")
    sample = panel.sample(100, random_state=99)
    for _, r in sample.iterrows():
        g = px[px["stock_id"] == r["stock_id"]]
        i = int(np.searchsorted(sessions, np.datetime64(r["date"])))
        if pd.Timestamp(sessions[i + 21]) > DEV_END:
            assert np.isnan(r["fwd_20"])
            continue
        d = g["date"].to_numpy(dtype="datetime64[ns]")
        a = g["adj_close"].to_numpy(float)
        p_in = a[np.searchsorted(d, sessions[i + 1], side="right") - 1]
        p_out = a[np.searchsorted(d, sessions[i + 21], side="right") - 1]
        assert np.isclose(p_out / p_in - 1, r["fwd_20"], rtol=1e-5, atol=1e-6)


def test_panel_rows_are_members_and_unique(data):
    _, panel = data
    spells = pd.read_csv(Path(__file__).resolve().parents[1] / "data/reference/nifty500_membership.csv",
                         parse_dates=["start", "end"])
    j = panel[["stock_id", "date"]].merge(spells, on="stock_id", how="left")
    live = (j["date"] >= j["start"]) & (j["end"].isna() | (j["date"] < j["end"]))
    assert j.assign(live=live).groupby(["stock_id", "date"])["live"].any().all()
    assert not panel.duplicated(["stock_id", "date"]).any()


@pytest.mark.skipif(not SCORES.exists(), reason="scores not built")
def test_within_day_label_permutation_kills_ic(data):
    _, panel = data
    sc = pd.read_parquet(SCORES, columns=["date", "stock_id", "score_ridge_20"])
    d = sc.merge(panel[["date", "stock_id", "fwd_20"]], on=["date", "stock_id"]).dropna()
    rng = np.random.default_rng(0)
    perm = d["fwd_20"].to_numpy().copy()
    for _, idx in d.groupby("date").indices.items():
        perm[idx] = perm[rng.permutation(idx)]
    d = d.assign(p=perm)
    rs, rl = d.groupby("date")["score_ridge_20"].rank(), d.groupby("date")["p"].rank()
    ic = pd.DataFrame({"date": d["date"], "a": rs, "b": rl}).groupby("date").apply(
        lambda g: np.corrcoef(g["a"], g["b"])[0, 1], include_groups=False)
    assert abs(ic.mean()) < 0.01
