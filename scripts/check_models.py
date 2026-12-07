"""Targeted suspicion checks on the out-of-sample model scores (run after scripts/run_models.py).

The 20d IC is above the protocol's 0.05 suspicion line, so this checks whether it is real:
  - one session staler: score from t-1 used at t (a one-day leak would make the IC collapse);
  - non-overlapping signal days (every 20th session, all 20 offsets);
  - labels after a last trade and |fwd_20| > 50% removed;
  - the strongest single features on the same test days (sub-period of investigation 2's logged diagnostics);
  - rank agreement between LightGBM and ridge scores.
No model is refit and no new configuration is evaluated, so nothing is written to the trial log.
"""
import json

import numpy as np
import pandas as pd

from imvf.config import repo_path
from imvf.research.metrics import daily_ic, summarize_ic
from imvf.research.panel import load_research_panel

INTERIM = repo_path("data/interim/research")
RES = repo_path("results/models")

sc = pd.read_parquet(INTERIM / "scores_dev.parquet")
panel = load_research_panel("dev")[["stock_id", "date", "fwd_5", "fwd_20", "fwd_60", "exit_after_last_trade_20",
                                    "mom_12_1", "vol_60", "high_52w"]]
df = sc.merge(panel, on=["stock_id", "date"], how="left", validate="1:1")
assert len(df) == len(sc)
out = {}


def s(ic):
    r = summarize_ic(ic)
    return {k: round(r[k], 4) for k in ("mean_ic", "ci_low", "ci_high")} | {"days": r["days"]}


# 1. one session staler: score of the stock's previous universe row, only if that row is the previous session
sessions = pd.DatetimeIndex(sorted(panel["date"].unique()))
df = df.sort_values(["stock_id", "date"]).reset_index(drop=True)
pos = sessions.get_indexer(df["date"])
prev_pos = df.groupby("stock_id")["date"].shift(1).map(lambda d: sessions.get_loc(d) if pd.notna(d) else -9)
consecutive = (pos - prev_pos.to_numpy()) == 1
for m in ("lgbm_20", "ridge_20"):
    df[f"stale_{m}"] = df.groupby("stock_id")[f"score_{m}"].shift(1).where(consecutive)
    out[f"stale_{m}"] = {"base": s(daily_ic(df, f"score_{m}", "fwd_20", verbose=False)),
                         "one_session_staler": s(daily_ic(df, f"stale_{m}", "fwd_20", verbose=False))}

# 2. non-overlapping days
for m in ("lgbm_20", "ridge_20"):
    ic = daily_ic(df, f"score_{m}", "fwd_20", verbose=False)
    means = [ic.iloc[k::20].mean() for k in range(20)]
    sub = ic.iloc[0::20]
    out[f"nonoverlap_{m}"] = {"offset0_mean": round(sub.mean(), 4), "offset0_t": round(sub.mean() / sub.std() * np.sqrt(len(sub)), 2),
                              "n": len(sub), "range_over_offsets": [round(min(means), 4), round(max(means), 4)]}

# 3. label filters
for m in ("lgbm_20", "ridge_20"):
    keep = ~df["exit_after_last_trade_20"] & ~(df["fwd_20"].abs() > 0.5)
    out[f"label_filter_{m}"] = {"rows_removed": int((~keep & df["fwd_20"].notna()).sum()),
                                "ic": s(daily_ic(df[keep], f"score_{m}", "fwd_20", verbose=False))}

# 4. single features on the same days (raw sign as in investigation 2's diagnostics; low_vol = -vol_60)
df["neg_vol_60"] = -df["vol_60"]
out["single_features_same_days_20"] = {f: s(daily_ic(df, f, "fwd_20", verbose=False))
                                       for f in ("high_52w", "mom_12_1", "neg_vol_60")}

# 5. how similar are the two models' rankings
for h in (5, 20, 60):
    rc = df.groupby("date")[[f"score_lgbm_{h}", f"score_ridge_{h}"]].corr(method="spearman").xs(
        f"score_lgbm_{h}", level=1)[f"score_ridge_{h}"]
    out[f"rank_corr_lgbm_ridge_{h}"] = {"mean": round(rc.mean(), 3), "p10": round(rc.quantile(0.1), 3),
                                        "by_year": rc.groupby(rc.index.year).mean().round(3).to_dict()}
    ties = df.groupby("date")[f"score_lgbm_{h}"].nunique()
    out[f"lgbm_{h}_distinct_scores_per_day"] = ties.groupby(ties.index.year).median().to_dict()

(RES / "suspicion_checks.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
