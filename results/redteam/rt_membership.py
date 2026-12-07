"""Red-team checks 3, 7, 9: membership mask vs spells file, survivorship, duplicates / renames."""
import json

import numpy as np
import pandas as pd

from imvf.research.panel import load_research_panel

SEED = 777
spells = pd.read_csv("data/reference/nifty500_membership.csv", parse_dates=["start", "end"])
panel = load_research_panel("dev")[["stock_id", "date"]]
prices = pd.read_parquet("/home/claude/imvf_data/interim/prices.parquet",
                         columns=["date", "stock_id", "symbol", "isin"])
out = {}


def member_direct(stock, day):
    s = spells[spells["stock_id"] == stock]
    return bool(((s["start"] <= day) & (s["end"].isna() | (day < s["end"]))).any())


# --- 3a: 20 random (stock, date) pairs from ALL price rows in the dev window (members and non-members)
dev_px = prices[(prices["date"] >= "2014-01-01") & (prices["date"] <= "2023-12-29")]
in_panel = set(zip(panel["stock_id"], panel["date"]))
rng = np.random.default_rng(SEED)
# 10 from panel rows, 10 from price rows of stocks that are in the spells file but not in the panel that day
pick_mem = panel.sample(10, random_state=SEED)
ever = set(spells["stock_id"])
cand = dev_px[dev_px["stock_id"].isin(ever)]
cand = cand[[(a, b) not in in_panel for a, b in zip(cand["stock_id"], cand["date"])]]
pick_non = cand.sample(10, random_state=SEED)
pairs = []
for df, expect_panel in ((pick_mem, True), (pick_non, False)):
    for _, r in df.iterrows():
        direct = member_direct(r["stock_id"], r["date"])
        pairs.append({"stock_id": r["stock_id"], "date": str(r["date"].date()), "in_panel": expect_panel,
                      "member_by_spells": direct, "agree": direct == expect_panel})
out["random_pairs_agree"] = f"{sum(p['agree'] for p in pairs)}/{len(pairs)}"
out["random_pairs"] = pairs

# --- 3b: full consistency: every panel row is a member by direct interval test (vectorised independent join)
j = panel.merge(spells, on="stock_id", how="left")
j["live"] = (j["date"] >= j["start"]) & (j["end"].isna() | (j["date"] < j["end"]))
per_row = j.groupby(["stock_id", "date"])["live"].any()
out["panel_rows_not_member"] = int((~per_row).sum())
# and every member with a price on a dev day is in the panel
dm = dev_px.merge(spells, on="stock_id", how="inner")
dm = dm[(dm["date"] >= dm["start"]) & (dm["end"].isna() | (dm["date"] < dm["end"]))]
dm_keys = set(zip(dm["stock_id"], dm["date"]))
out["member_price_rows_missing_from_panel"] = len(dm_keys - in_panel)
out["panel_rows_not_in_member_price_rows"] = len(in_panel - dm_keys)

# --- 3c: boundary days: 3 spells with an inclusion and exclusion inside the dev window
sessions = pd.DatetimeIndex(sorted(prices["date"].unique())).to_numpy()
bnd = spells[(spells["start"] > "2015-01-01") & (spells["end"] < "2023-06-01")].sample(3, random_state=SEED)
bchk = []
for _, s in bnd.iterrows():
    st = s["stock_id"]
    ds = set(panel.loc[panel["stock_id"] == st, "date"])
    k0 = np.searchsorted(sessions, np.datetime64(s["start"]))           # first session >= start
    k1 = np.searchsorted(sessions, np.datetime64(s["end"]))             # first session >= end
    bchk.append({"stock": st, "start": str(s["start"].date()), "end": str(s["end"].date()),
                 "session_before_start_in_panel": pd.Timestamp(sessions[k0 - 1]) in ds,
                 "first_session_on_or_after_start_in_panel": pd.Timestamp(sessions[k0]) in ds,
                 "last_session_before_end_in_panel": pd.Timestamp(sessions[k1 - 1]) in ds,
                 "first_session_on_or_after_end_in_panel": pd.Timestamp(sessions[k1]) in ds})
out["boundary"] = bchk

# --- 3d: members with no price (fall out silently?) per day
n_members = []
for day in pd.DatetimeIndex(sessions)[(pd.DatetimeIndex(sessions) >= "2014-01-01") & (pd.DatetimeIndex(sessions) <= "2023-12-29")]:
    live = ((spells["start"] <= day) & (spells["end"].isna() | (spells["end"] > day))).sum()
    n_members.append((day, live))
nm = pd.Series(dict(n_members))
npanel = panel.groupby("date").size()
gap = (nm - npanel)
out["members_minus_priced_per_day"] = {"min": int(gap.min()), "max": int(gap.max()),
                                       "mean": float(gap.mean()), "days_gap_gt_3": int((gap > 3).sum())}

# --- 7: survivorship
today = pd.read_csv("data/reference/nifty500_constituents_2026-12-04.csv")
sym_col = [c for c in today.columns if c.lower() in ("symbol", "stock_id")][0]
today_ids = set(today[sym_col].str.upper())
m2015 = set(spells.loc[(spells["start"] <= "2015-06-30") & (spells["end"].isna() | (spells["end"] > "2015-06-30")),
                       "stock_id"])
out["members_2015_06_30"] = len(m2015)
out["members_2015_not_in_today_list"] = len(m2015 - today_ids)
last_trade = prices.groupby("stock_id")["date"].max()
gone = sorted(s for s in m2015 if last_trade.get(s, pd.Timestamp("2099-01-01")) < pd.Timestamp("2023-12-29"))
ex = []
for s in gone[:200]:
    pr = panel[panel["stock_id"] == s]
    if len(pr):
        ex.append({"stock": s, "last_trade": str(last_trade[s].date()), "panel_rows": len(pr),
                   "last_panel_date": str(pr["date"].max().date())})
out["n_2015_members_that_stopped_trading_before_2024"] = len(gone)
out["delisted_examples"] = ex[:6]

# --- 9: duplicates and renames
out["panel_duplicate_keys"] = int(panel.duplicated(["stock_id", "date"]).sum())
pxd = prices.merge(panel, on=["stock_id", "date"])
dup_isin = pxd.groupby(["date", "isin"])["stock_id"].nunique()
out["panel_days_with_same_isin_under_two_ids"] = int((dup_isin > 1).sum())
dup_sym = pxd.groupby(["date", "symbol"])["stock_id"].nunique()
out["panel_days_with_same_symbol_under_two_ids"] = int((dup_sym > 1).sum())
if (dup_isin > 1).any():
    out["isin_dup_examples"] = dup_isin[dup_isin > 1].head(5).reset_index().astype(str).to_dict("records")
# one stock_id with two isins on the same day (would mean two securities merged under one id)
out["prices_rows_dup_stock_day"] = int(prices.duplicated(["stock_id", "date"]).sum())
print(json.dumps(out, indent=1, default=str))
json.dump(out, open("results/redteam/membership_checks.json", "w"), indent=1, default=str)
