"""Reconciling announcements with dated official lists."""
import pandas as pd

from imvf.data.membership_build import reconcile, rebalance_dates

D = pd.Timestamp
SESSIONS = pd.bdate_range("2019-01-01", "2020-12-31")


def ev(rows):
    return pd.DataFrame([{"effective_date": D(d), "symbol": s, "action": a, "announcement_date": d,
                          "source_url": "u", "note": ""} for d, s, a in rows])


def test_rebalance_dates_are_last_sessions_of_march_and_september():
    assert rebalance_dates(SESSIONS)[:2] == [D("2019-03-29"), D("2019-09-30")]


def test_missing_announcement_is_inferred_and_contradiction_dropped():
    cps = {D("2019-01-15"): {"A", "B", "C"}, D("2020-12-31"): {"A", "B", "D"}}
    # announced: D in on 2019-09-30; a bogus inclusion of Z; C's exit is not announced
    events = ev([("2019-09-30", "D", "include"), ("2020-03-31", "Z", "include")])
    first = {"A": D("2010-01-01"), "B": D("2010-01-01"), "C": D("2010-01-01"), "D": D("2010-01-01")}
    last = {"C": D("2020-06-15")}
    out, log = reconcile(events, cps, SESSIONS, first, last)
    assert set(zip(log["kind"], log["symbol"])) == {("dropped", "Z"), ("inferred", "C")}
    c = out[out["symbol"] == "C"].iloc[0]
    assert c["action"] == "exclude" and c["effective_date"] == D("2020-06-16")   # day after last trade
    # walking back from the newest list through the kept events reproduces the older list
    state = set(cps[D("2020-12-31")])
    for r in out.sort_values("effective_date", ascending=False).itertuples():
        (state.discard if r.action == "include" else state.add)(r.symbol)
    assert state == cps[D("2019-01-15")]
