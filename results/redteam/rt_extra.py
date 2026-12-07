"""Red-team extras: stale/suspended labels, stock_id reuse, ridge alpha refit (2019, h=20) on validation only."""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from imvf.research.models import RANK_COLS, cross_sectional_ranks, make_window, ridge_closed_form
from imvf.research.panel import load_research_panel

FEATS = ["mom_12_1", "rev_1m", "rev_1w", "vol_60", "max_ret_21", "illiq_60", "adv_60", "adv_trend",
         "high_52w", "ma_200"]
out = {}
px = pd.read_parquet("/home/claude/imvf_data/interim/prices.parquet", columns=["stock_id", "date", "isin", "series"])
S = pd.DatetimeIndex(sorted(px["date"].unique()))
pos = pd.Series(np.arange(len(S)), index=S)
panel = load_research_panel("dev")[["stock_id", "date", *FEATS, "fwd_20", "exit_after_last_trade_20"]]
sc = pd.read_parquet("/home/claude/imvf_data/interim/research/scores_dev.parquet")
d = sc.merge(panel, on=["date", "stock_id"], validate="1:1")

# --- trading days inside each test row's 20d label window (sessions p+1 .. p+21), via per-stock cumulative counts
uni = set(d["stock_id"])
pxu = px[px["stock_id"].isin(uni)]
cols = pd.Index(sorted(uni))
tarr = np.zeros((len(S), len(cols)), dtype=bool)
tarr[pos.reindex(pxu["date"]).to_numpy(), cols.get_indexer(pxu["stock_id"])] = True
traded = pd.DataFrame(tarr, index=S, columns=cols)
cum = traded.cumsum().to_numpy()
p = pos.reindex(d["date"]).to_numpy()
c = traded.columns.get_indexer(d["stock_id"])
ok = p + 21 < len(S)
n_tr = np.full(len(d), np.nan)
n_tr[ok] = cum[p[ok] + 21, c[ok]] - cum[p[ok], c[ok]]          # sessions p+1..p+21 (21 sessions)
d["n_traded_label"] = n_tr
d["entry_traded"] = np.where(ok, traded.to_numpy()[np.minimum(p + 1, len(S) - 1), c], False)
lab = d["fwd_20"].notna()
out["test_rows_with_label"] = int(lab.sum())
out["share_label_rows_entry_not_traded"] = float((~d.loc[lab, "entry_traded"]).mean())
out["share_label_rows_traded_lt_15_of_21"] = float((d.loc[lab, "n_traded_label"] < 15).mean())
out["share_label_rows_fwd20_exactly_zero"] = float((d.loc[lab, "fwd_20"] == 0).mean())


def ic(df, s):
    r = []
    for _, g in df[["date", s, "fwd_20"]].dropna().groupby("date"):
        if len(g) >= 100:
            r.append(spearmanr(g[s], g["fwd_20"]).statistic)
    return float(np.mean(r))


full = d[(d["n_traded_label"] == 21) & d["entry_traded"] & ~d["exit_after_last_trade_20"]]
out["ic20_fully_traded_label_windows_only"] = {"rows_kept": len(full), "rows_dropped": int(len(d) - len(full)),
                                               "lgbm": ic(full, "score_lgbm_20"), "ridge": ic(full, "score_ridge_20"),
                                               "momentum": ic(full, "mom_12_1")}
# by year for the 2018-19 concentration
by = {}
for y in (2018, 2019):
    a, b = d[d["date"].dt.year == y], full[full["date"].dt.year == y]
    by[y] = {"ridge_all": ic(a, "score_ridge_20"), "ridge_fully_traded": ic(b, "score_ridge_20"),
             "lowvol_all": -ic(a, "vol_60"), "momentum_all": ic(a, "mom_12_1")}
out["ic20_2018_2019"] = by

# --- stock_id reuse: ids in the dev universe mapping to >1 issuer (ISIN chars 3-7) over their life
pu = px[px["stock_id"].isin(uni)].copy()
pu["issuer"] = pu["isin"].str[2:7]
iss = pu.groupby("stock_id")["issuer"].nunique()
multi = iss[iss > 1]
ex = []
for sid in multi.index[:10]:
    g = pu[pu["stock_id"] == sid].groupby("issuer")["date"].agg(["min", "max"]).sort_values("min")
    ex.append({"stock_id": sid, "issuers": {k: f"{v['min'].date()}..{v['max'].date()}" for k, v in g.iterrows()}})
out["universe_ids_with_multiple_issuer_codes"] = int(len(multi))
out["multi_issuer_examples"] = ex
# largest trading gaps inside the universe ids (a reused id would show a multi-year gap)
pu = pu.sort_values(["stock_id", "date"])
gap = pu.groupby("stock_id")["date"].diff().dt.days
pu["gap"] = gap
big = pu[pu["gap"] > 365][["stock_id", "date", "gap"]]
out["universe_ids_with_gap_gt_1y"] = big.astype(str).to_dict("records")[:10]

# --- ridge alpha refit for 2019, h=20, using only the validation block, with my own masks
df = load_research_panel("dev")[["stock_id", "date", *FEATS, "fwd_20"]].sort_values(["date", "stock_id"]).reset_index(drop=True)
df = df.join(cross_sectional_ranks(df, FEATS))
df["t_20"] = df.groupby("date")["fwd_20"].rank(pct=True)
sessions = pd.DatetimeIndex(sorted(df["date"].unique()))
ridx = sessions.get_indexer(df["date"])
w = make_window(sessions, 2019, 20)
exit_i = ridx + 21
tr = (exit_i < w.val_first) & df["t_20"].notna().to_numpy()
va = (ridx >= w.val_first) & (exit_i < w.test_first) & df["t_20"].notna().to_numpy()
te = (ridx >= w.test_first) & (ridx <= w.test_last)
X = df[RANK_COLS].to_numpy(float); y = df["t_20"].to_numpy(float)
tab = []
for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
    f = ridge_closed_form(X[tr], y[tr], a)
    v = df.loc[va, ["date", "fwd_20"]].assign(s=f.predict(X[va]))
    t = df.loc[te, ["date", "fwd_20"]].assign(s=f.predict(X[te]))
    tab.append({"alpha": a, "val_ic": ic(v.rename(columns={"s": "sc"}), "sc"),
                "test_ic_not_used": ic(t.rename(columns={"s": "sc"}), "sc")})
stored = pd.read_csv("results/models/ridge_alphas.csv").query("horizon == 20 and test_year == 2019")
out["ridge_alpha_2019_refit"] = {"mine": tab, "stored_chosen": float(stored.loc[stored["chosen"], "alpha"].iloc[0]),
                                 "stored_val_ic": stored["val_mean_ic"].round(6).tolist()}
print(json.dumps(out, indent=1, default=str))
json.dump(out, open("results/redteam/extra_checks.json", "w"), indent=1, default=str)
