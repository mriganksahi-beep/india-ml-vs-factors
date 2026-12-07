"""Red-team checks 4, 5, 6, 8: ranking/inputs, walk-forward windows, adjustment leakage, placebo.

Uses stored scores (no retraining except a cheap ridge refit for one split). Dev panel only.
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from imvf.research.panel import load_research_panel

FEATS = ["mom_12_1", "rev_1m", "rev_1w", "vol_60", "max_ret_21", "illiq_60", "adv_60", "adv_trend",
         "high_52w", "ma_200"]
MODELS = "/home/claude/imvf_data/interim/research/models"
out = {}

panel = load_research_panel("dev")[["stock_id", "date", *FEATS, "fwd_5", "fwd_20", "fwd_60",
                                    "exit_after_last_trade_20"]]
sc = pd.read_parquet("/home/claude/imvf_data/interim/research/scores_dev.parquet")
out["scores_dup_keys"] = int(sc.duplicated(["date", "stock_id"]).sum())
d = sc.merge(panel, on=["date", "stock_id"], how="left", validate="1:1")
out["scores_rows"] = len(sc)
out["scores_rows_without_panel_match"] = int(d["fwd_20"].isna().sum() - panel.loc[
    panel["date"].dt.year.between(2016, 2023), "fwd_20"].isna().sum())


def ic_daily(df, s, lab, min_names=100):
    res = {}
    for day, g in df[["date", s, lab]].dropna().groupby("date"):
        if len(g) >= min_names:
            res[day] = spearmanr(g[s], g[lab]).statistic
    return pd.Series(res)


# ---------------- 8a: independent recompute of headline ICs (scipy per day)
ic_l = ic_daily(d, "score_lgbm_20", "fwd_20")
ic_r = ic_daily(d, "score_ridge_20", "fwd_20")
ic_m = ic_daily(d, "mom_12_1", "fwd_20")
out["recomputed_ic_20"] = {"lgbm": ic_l.mean(), "ridge": ic_r.mean(), "momentum_same_days": ic_m.mean(),
                           "days": len(ic_l)}
pfull = panel.copy()
out["recomputed_momentum_ic_20_2014_2023"] = ic_daily(pfull, "mom_12_1", "fwd_20").mean()

# ---------------- 8b: placebo - permute fwd_20 within each day, 20 permutations
rng = np.random.default_rng(2026)
plc = {"lgbm": [], "ridge": [], "momentum": []}
for k in range(20):
    perm = d["fwd_20"].to_numpy().copy()
    for _, idx in d.groupby("date").indices.items():
        perm[idx] = perm[rng.permutation(idx)]
    dd = d[["date", "score_lgbm_20", "score_ridge_20", "mom_12_1"]].assign(p=perm)
    # vectorised Spearman: per-day ranks then Pearson
    dd = dd.dropna()
    for col, key in (("score_lgbm_20", "lgbm"), ("score_ridge_20", "ridge"), ("mom_12_1", "momentum")):
        rs = dd.groupby("date")[col].rank(); rl = dd.groupby("date")["p"].rank()
        tmp = pd.DataFrame({"date": dd["date"], "a": rs, "b": rl})
        c = tmp.groupby("date").apply(lambda g: np.corrcoef(g["a"], g["b"])[0, 1], include_groups=False)
        plc[key].append(float(c.mean()))
out["placebo_20_perms"] = {k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                           for k, v in plc.items()}

# ---------------- 4: per-day ranking -> stored scores, for 2 random days per test year (all rows that day)
coefs = pd.read_csv("results/models/ridge_coefs.csv")
rng2 = np.random.default_rng(4)
rank_chk = []
for y in range(2016, 2024):
    days = sorted(d.loc[d["test_year"] == y, "date"].unique())
    booster = lgb.Booster(model_file=f"{MODELS}/lgbm_20_{y}.txt")
    c = coefs[(coefs["horizon"] == 20) & (coefs["test_year"] == y)].iloc[0]
    for day in rng2.choice(days, 2, replace=False):
        g = panel[panel["date"] == day]                         # that day's universe only
        X = np.column_stack([np.where(g[f].isna(), np.nan,
                                      rankdata(g[f].fillna(np.inf), method="average") / g[f].notna().sum())
                             for f in FEATS])
        # rankdata with NaN->inf puts NaNs last; non-NaN ranks are unaffected
        ridge = c["intercept"] + np.where(np.isnan(X), 0.5, X) @ c[FEATS].to_numpy(float)
        lg = booster.predict(X)
        st = sc[sc["date"] == day].set_index("stock_id").loc[g["stock_id"]]
        rank_chk.append({"year": y, "date": str(pd.Timestamp(day).date()), "n": len(g),
                         "max_abs_diff_ridge": float(np.max(np.abs(ridge - st["score_ridge_20"].to_numpy()))),
                         "max_abs_diff_lgbm": float(np.max(np.abs(lg - st["score_lgbm_20"].to_numpy())))})
out["rank_recompute"] = rank_chk

# Does the ridge NaN fill correlate with the label? (fill pattern is a function of feature history only)
anynan = d[FEATS].isna().any(axis=1)
out["rows_with_any_nan_input_test_years"] = float(anynan.mean())
out["mean_fwd20_rank_nan_rows_vs_all"] = float(
    d.assign(t=d.groupby("date")["fwd_20"].rank(pct=True)).loc[anynan, "t"].mean())

# ---------------- 5: walk-forward windows recomputed from the market calendar
px_dates = pd.read_parquet("/home/claude/imvf_data/interim/prices.parquet", columns=["date"])["date"]
S = pd.DatetimeIndex(sorted(px_dates.unique()))
pos = pd.Series(np.arange(len(S)), index=S)
w = pd.read_csv("results/models/walkforward_windows.csv")
wf = []
for _, r in w.iterrows():
    h = int(r["horizon"])
    tl, vf, vlk, vbl, tf = (pos[pd.Timestamp(r[c])] for c in
                            ("train_last", "val_first", "val_last_signal", "val_block_last", "test_first"))
    first_year_session = pos[S[S.year == r["test_year"]][0]]
    ok = {
        "test_first_is_first_session_of_year": tf == first_year_session,
        "val_block_ends_day_before_test": vbl == tf - 1,
        "train_last_exit_before_val": tl + 1 + h < vf,
        "train_last_is_max_allowed": tl + 1 + h == vf - 1,
        "val_last_exit_before_test": vlk + 1 + h < tf,
        "val_last_is_max_allowed": vlk + 1 + h == tf - 1,
        "val_len_126": tf - vf == 126,
        "stated_exit_dates_match": (S[tl + 1 + h] == pd.Timestamp(r["train_last_label_exit"])) and
                                   (S[vlk + 1 + h] == pd.Timestamp(r["val_last_label_exit"])),
    }
    # early stopping: saved model tree count equals best_iteration
    b = lgb.Booster(model_file=f"{MODELS}/lgbm_{h}_{r['test_year']}.txt")
    ok["saved_trees_eq_best_iter"] = b.num_trees() == int(r["best_iteration"])
    wf.append({"year": int(r["test_year"]), "h": h, "all_ok": all(ok.values()),
               **{k: bool(v) for k, v in ok.items() if not v}})
out["walkforward_all_ok"] = all(x["all_ok"] for x in wf)
out["walkforward_failures"] = [x for x in wf if not x["all_ok"]]

# test rows scored by model whose year matches & is after val
out["score_year_mismatch"] = int((sc["date"].dt.year != sc["test_year"]).sum())

# ---------------- 6: adjusted-price identity: adj_close[t]/adj_close[t-1] - 1 == ret[t] for every row
px = pd.read_parquet("/home/claude/imvf_data/interim/prices.parquet",
                     columns=["stock_id", "date", "adj_close", "ret", "close"])
px = px.sort_values(["stock_id", "date"]).reset_index(drop=True)
prev = px.groupby("stock_id")["adj_close"].shift(1)
implied = px["adj_close"].astype("float64") / prev.astype("float64") - 1
okrow = prev.notna() & px["ret"].notna()
err = (implied[okrow] - px.loc[okrow, "ret"].astype("float64")).abs()
out["adj_identity_rows"] = int(okrow.sum())
out["adj_identity_max_abs_err"] = float(err.max())
out["adj_identity_rows_err_gt_1e-5"] = int((err > 1e-5).sum())
del prev, implied

# Universe stock-days whose label window or feature window contains a non-trivial adjustment day
aud = pd.read_csv("/home/claude/imvf_data/interim/adjustments_audit.csv", parse_dates=["date"])
aud = aud[aud["applied"]]
S_dev = S
ev_pos = aud.assign(p=pos.reindex(aud["date"]).to_numpy())
u = panel[["stock_id", "date"]].assign(p=pos.reindex(panel["date"]).to_numpy())
counts = {}
for src, g in ev_pos.groupby("source"):
    m = u.merge(g[["stock_id", "p"]].rename(columns={"p": "ep"}), on="stock_id")
    lab = ((m["ep"] > m["p"] + 1) & (m["ep"] <= m["p"] + 21))           # inside label (entry, exit]
    feat_future = (m["ep"] > m["p"]) & (m["ep"] <= m["p"] + 1)           # event on t+1 = entry day
    counts[src] = {"events": len(g), "stock_days_with_event_in_label_window": int(lab.sum()),
                   "stock_days_with_event_on_entry_day": int(feat_future.sum())}
out["adjustment_events_vs_universe"] = counts
out["universe_stock_days"] = len(panel)

# IC impact: drop test rows whose 20d label window contains a demerger / price_matched / prev_close reset
risky = aud[aud["source"].isin(["demerger_neutralised", "nse_ca_price_matched", "nse_prev_close"])]
rp = risky.assign(ep=pos.reindex(risky["date"]).to_numpy())[["stock_id", "ep"]]
dm = d[["date", "stock_id"]].assign(p=pos.reindex(d["date"]).to_numpy()).reset_index()
mm = dm.merge(rp, on="stock_id")
hit_idx = mm.loc[(mm["ep"] > mm["p"]) & (mm["ep"] <= mm["p"] + 21), "index"].unique()
dclean = d.drop(index=hit_idx)
out["ic20_excluding_risky_adjustment_labels"] = {
    "rows_dropped": int(len(hit_idx)),
    "lgbm": float(ic_daily(dclean, "score_lgbm_20", "fwd_20").mean()),
    "ridge": float(ic_daily(dclean, "score_ridge_20", "fwd_20").mean())}

# Also: all applied adjustments (any source) inside the label window
allp = aud.assign(ep=pos.reindex(aud["date"]).to_numpy())[["stock_id", "ep"]]
mm = dm.merge(allp, on="stock_id")
hit_all = mm.loc[(mm["ep"] > mm["p"]) & (mm["ep"] <= mm["p"] + 21), "index"].unique()
dclean = d.drop(index=hit_all)
out["ic20_excluding_any_adjustment_labels"] = {
    "rows_dropped": int(len(hit_all)),
    "lgbm": float(ic_daily(dclean, "score_lgbm_20", "fwd_20").mean()),
    "ridge": float(ic_daily(dclean, "score_ridge_20", "fwd_20").mean())}

print(json.dumps(out, indent=1, default=str))
json.dump(out, open("results/redteam/model_checks.json", "w"), indent=1, default=str)
