"""Red-team checks 1 and 2: independent re-implementation of labels and features on random samples.

Independent of imvf.research.{labels,features}: uses plain per-stock numpy arrays and loops.
Run: IMVF_DATA_ROOT=... PYTHONPATH=src python3 results/redteam/rt_labels_features.py
"""
import json
import sys

import numpy as np
import pandas as pd

from imvf.research.panel import load_research_panel   # dev only

PRICES = "/home/claude/imvf_data/interim/prices.parquet"
DEV_END = pd.Timestamp("2023-12-29")
SEED = 12345
N_PER_YEAR = 25      # 10 years x 25 = 250 stock-days

prices = pd.read_parquet(PRICES, columns=["date", "stock_id", "adj_close", "ret", "turnover_inr"])
prices = prices.sort_values(["stock_id", "date"]).reset_index(drop=True)
sessions = np.array(sorted(prices["date"].unique()))
by_stock = {k: g for k, g in prices.groupby("stock_id", sort=False)}

panel = load_research_panel("dev")
rng = np.random.default_rng(SEED)
panel["year"] = panel["date"].dt.year
sample_idx = []
for y, g in panel.groupby("year"):
    sample_idx.extend(rng.choice(g.index.to_numpy(), N_PER_YEAR, replace=False).tolist())
# Add deliberately hard cases: labels running past the last trade, and the last labelled days before DEV_END.
hard = panel.index[panel["exit_after_last_trade_20"]].to_numpy()
sample_idx.extend(rng.choice(hard, min(25, len(hard)), replace=False).tolist())
tail = panel.index[(panel["date"] >= "2023-11-20")].to_numpy()
sample_idx.extend(rng.choice(tail, 25, replace=False).tolist())
sample = panel.loc[sorted(set(sample_idx))]


def price_on_or_before(g, day):
    """Last adj_close of the stock on or before `day` (stale fill; cash after last trade)."""
    d = g["date"].to_numpy()
    k = np.searchsorted(d, np.datetime64(day), side="right") - 1
    return np.nan if k < 0 else float(g["adj_close"].to_numpy()[k])


def label(stock, t, h):
    i = int(np.searchsorted(sessions, np.datetime64(t)))
    assert sessions[i] == np.datetime64(t)
    if i + 1 + h >= len(sessions) or pd.Timestamp(sessions[i + 1 + h]) > DEV_END:
        return np.nan
    g = by_stock[stock]
    return price_on_or_before(g, sessions[i + 1 + h]) / price_on_or_before(g, sessions[i + 1]) - 1


def window(arr, k, n):
    return arr[max(0, k - n + 1): k + 1]


def nn(x):
    return x[~np.isnan(x)]


def feats(stock, t):
    g = by_stock[stock]
    k = int(np.flatnonzero(g["date"].to_numpy() == np.datetime64(t))[0])
    ac = g["adj_close"].to_numpy(float)
    r = g["ret"].to_numpy(float)
    tv = g["turnover_inr"].to_numpy(float)
    out = {}
    out["mom_12_1"] = ac[k - 21] / ac[k - 252] - 1 if k >= 252 else np.nan
    out["rev_1m"] = ac[k] / ac[k - 21] - 1 if k >= 21 else np.nan
    out["rev_1w"] = ac[k] / ac[k - 5] - 1 if k >= 5 else np.nan
    w = nn(window(r, k, 60)); out["vol_60"] = np.std(w, ddof=1) if len(w) >= 50 else np.nan
    w = nn(window(r, k, 21)); out["max_ret_21"] = w.max() if len(w) >= 18 else np.nan
    am = np.where(tv > 0, np.abs(r) / (tv / 1e7), np.nan)
    w = nn(window(am, k, 60)); out["illiq_60"] = np.log(w.mean()) if len(w) >= 50 and w.mean() > 0 else np.nan
    w = nn(window(tv, k, 60)); m = np.median(w) if len(w) >= 50 else np.nan
    out["adv_60"] = np.log(m) if m > 0 else np.nan
    w20, w120 = nn(window(tv, k, 20)), nn(window(tv, k, 120))
    m20 = np.median(w20) if len(w20) >= 18 else np.nan
    m120 = np.median(w120) if len(w120) >= 100 else np.nan
    out["adv_trend"] = np.log(m20 / m120) if (m20 > 0 and m120 > 0) else np.nan
    w = nn(window(ac, k, 252)); out["high_52w"] = ac[k] / w.max() if len(w) >= 200 else np.nan
    w = nn(window(ac, k, 200)); out["ma_200"] = ac[k] / w.mean() - 1 if len(w) >= 180 else np.nan
    out["_rows_before"] = k
    return out


FEATS = ["mom_12_1", "rev_1m", "rev_1w", "vol_60", "max_ret_21", "illiq_60", "adv_60", "adv_trend",
         "high_52w", "ma_200"]
rows = []
for _, r in sample.iterrows():
    rec = {"stock_id": r["stock_id"], "date": r["date"].date().isoformat()}
    for h in (5, 20, 60):
        mine = label(r["stock_id"], r["date"], h)
        rec[f"fwd_{h}_mine"], rec[f"fwd_{h}_panel"] = mine, r[f"fwd_{h}"]
    f = feats(r["stock_id"], r["date"])
    rec["rows_before"] = f["_rows_before"]
    for c in FEATS:
        rec[f"{c}_mine"], rec[f"{c}_panel"] = f[c], r[c]
    rows.append(rec)
res = pd.DataFrame(rows)


def compare(a, b, rtol=1e-5, atol=1e-6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    close = np.isclose(a, b, rtol=rtol, atol=atol)
    return int((~(both_nan | close)).sum()), int(both_nan.sum())


summary = {"n_sample": len(res), "years": sorted(sample["year"].unique().tolist())}
for c in [f"fwd_{h}" for h in (5, 20, 60)] + FEATS:
    bad, nan = compare(res[f"{c}_mine"], res[f"{c}_panel"])
    summary[c] = {"mismatches": bad, "both_nan": nan}
    if bad:
        m = ~(np.isclose(res[f"{c}_mine"], res[f"{c}_panel"], rtol=1e-5, atol=1e-6)
              | (res[f"{c}_mine"].isna() & res[f"{c}_panel"].isna()))
        print(c, "MISMATCH\n", res.loc[m, ["stock_id", "date", f"{c}_mine", f"{c}_panel"]].head(10).to_string())

# Purge at DEV_END: the last labelled signal day per horizon must be the session h+1 before DEV_END.
s_dev = sessions[sessions <= np.datetime64(DEV_END)]
purge = {}
for h in (5, 20, 60):
    last_lab = panel.loc[panel[f"fwd_{h}"].notna(), "date"].max()
    expected = pd.Timestamp(s_dev[len(s_dev) - 1 - (1 + h)])
    after = panel.loc[panel["date"] > expected, f"fwd_{h}"].notna().sum()
    purge[h] = {"last_signal_with_label": str(last_lab.date()), "expected": str(expected.date()),
                "labels_after_expected": int(after)}
summary["purge_at_dev_end"] = purge

# Non-member history: sampled rows whose stock had rows before its first panel appearance.
first_panel = panel.groupby("stock_id")["date"].min()
first_price = prices.groupby("stock_id")["date"].min()
pre = (first_panel - first_price.reindex(first_panel.index)).dt.days
summary["stocks_with_pre_membership_history"] = int((pre > 0).sum())
print(json.dumps(summary, indent=1))
res.to_csv("results/redteam/sample_labels_features.csv", index=False)
sys.exit(0)
