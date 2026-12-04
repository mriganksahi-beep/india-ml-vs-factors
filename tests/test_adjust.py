import numpy as np
import pandas as pd
import pytest

from imvf.data.adjust import add_adjusted_returns


def _stock(closes, prev_closes, dates, sid="S"):
    return pd.DataFrame({"stock_id": sid, "date": pd.to_datetime(dates),
                         "close": closes, "prev_close": prev_closes})


def _ev(rows):
    return pd.DataFrame(rows, columns=["stock_id", "ex_date", "factor"]).assign(
        ex_date=lambda d: pd.to_datetime(d["ex_date"]))


# Like Reliance's 1:1 bonus in Sept 2017: NSE leaves prev_close unadjusted.
BONUS_DAYS = ["2017-09-05", "2017-09-06", "2017-09-07", "2017-09-08"]
BONUS = _stock([1632.6, 1645.4, 818.1, 816.9], [1613.35, 1632.6, 1645.4, 818.1], BONUS_DAYS)


def test_unadjusted_bonus_without_event_list_looks_like_a_crash():
    out, _, suspects = add_adjusted_returns(BONUS, None)
    assert out.loc[2, "ret"] == pytest.approx(818.1 / 1645.4 - 1)       # about -50%
    assert len(suspects) == 1


def test_listed_bonus_is_applied():
    out, audit, suspects = add_adjusted_returns(BONUS, _ev([("S", "2017-09-07", 0.5)]))
    assert out.loc[2, "ret"] == pytest.approx(818.1 / (1645.4 * 0.5) - 1)   # about -0.6%
    assert suspects.empty
    assert audit["applied"].tolist() == [True]
    # backward-adjusted prices: pre-bonus closes halved, last close unchanged
    assert out["adj_close"].tolist() == pytest.approx([816.3, 822.7, 818.1, 816.9], rel=1e-6)


def test_ex_date_on_a_day_the_stock_did_not_trade_applies_to_next_trade():
    days = ["2020-01-02", "2020-01-03", "2020-01-08"]          # stock skipped 6th and 7th
    s = _stock([100.0, 101.0, 20.4], [99.0, 100.0, 101.0], days)
    out, audit, _ = add_adjusted_returns(s, _ev([("S", "2020-01-06", 0.2)]))   # 5-for-1 split
    assert out.loc[2, "ret"] == pytest.approx(20.4 / (101.0 * 0.2) - 1)
    assert audit.loc[0, "date"] == pd.Timestamp("2020-01-08")


def test_rescheduled_event_listed_twice_is_applied_once():
    out, audit, _ = add_adjusted_returns(
        BONUS, _ev([("S", "2017-09-06", 0.5), ("S", "2017-09-07", 0.5)]))
    applied = audit[audit["applied"]]
    assert applied["date"].tolist() == [pd.Timestamp("2017-09-07")]   # where the price actually dropped
    assert out.loc[1, "ret"] == pytest.approx(1645.4 / 1632.6 - 1)    # the false date is left alone


def test_no_double_adjustment_when_nse_also_reset_prev_close():
    s = BONUS.copy()
    s.loc[2, "prev_close"] = 822.7            # NSE adjusted this one
    out, audit, _ = add_adjusted_returns(s, _ev([("S", "2017-09-07", 0.5)]))
    assert out.loc[2, "ret"] == pytest.approx(818.1 / 822.7 - 1)
    assert audit["source"].tolist() == ["nse_corporate_action"]


def test_nse_base_price_reset_used_when_no_event_listed():
    # e.g. a demerger: NSE sets a new base price, no split/bonus in the list
    s = _stock([500.0, 300.0], [495.0, 310.0], ["2022-01-03", "2022-01-04"])
    out, audit, _ = add_adjusted_returns(s, None)
    assert out.loc[1, "ret"] == pytest.approx(300.0 / 310.0 - 1)
    assert audit["source"].tolist() == ["nse_prev_close"]


def test_first_day_is_nan_and_stocks_do_not_mix():
    other = _stock([10.0, 11.0], [10.0, 10.0], ["2017-09-05", "2017-09-06"], sid="T")
    out, _, _ = add_adjusted_returns(pd.concat([BONUS, other]), None)
    firsts = out.groupby("stock_id").head(1)
    assert firsts["ret"].isna().all()


def test_non_positive_price_raises():
    s = BONUS.copy()
    s.loc[1, "close"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        add_adjusted_returns(s, None)


def test_demerger_drop_is_not_a_loss():
    # Like Raymond, May 2025: price falls ~65% on the demerger ex-date.
    s = _stock([1560.0, 1564.3, 551.2, 560.0], [1550.0, 1560.0, 1564.3, 551.2],
               ["2025-05-12", "2025-05-13", "2025-05-14", "2025-05-15"])
    ev = pd.DataFrame({"stock_id": ["S"], "ex_date": pd.to_datetime(["2025-05-14"]),
                       "factor": [np.nan], "kind": ["demerger"]})
    out, audit, suspects = add_adjusted_returns(s, ev)
    assert out.loc[2, "ret"] == 0.0
    assert out.loc[3, "ret"] == pytest.approx(560.0 / 551.2 - 1)
    assert suspects.empty
    assert audit["source"].tolist() == ["demerger_neutralised"]


def _pm(sid, day, candidates):
    return pd.DataFrame({"stock_id": [sid], "ex_date": pd.to_datetime([day]), "factor": [np.nan],
                         "kind": ["price_matched"], "candidates": [candidates]})


GRUH_DAYS = ["2012-07-20", "2012-07-23", "2012-07-24", "2012-07-25"]


def test_price_matched_applies_the_one_candidate_that_fits():
    # GRUH, July 2012: listed as both 10 -> 5 and 10 -> 2; the price says 10 -> 2.
    s = _stock([750.0, 754.75, 157.1, 158.0], [745.0, 750.0, 754.75, 157.1], GRUH_DAYS)
    out, audit, suspects = add_adjusted_returns(s, _pm("S", "2012-07-24", "0.2;0.5"))
    assert out.loc[2, "ret"] == pytest.approx(157.1 / (754.75 * 0.2) - 1)
    assert suspects.empty
    assert audit[["source", "factor", "applied"]].values.tolist() == [["nse_ca_price_matched", 0.2, True]]


def test_price_matched_applies_nothing_when_ambiguous_or_no_fit():
    s = _stock([100.0, 100.0, 78.0, 78.0], [100.0, 100.0, 100.0, 78.0], GRUH_DAYS)
    for cands in ["0.75;0.8;0.833333", "0.5;0.2"]:     # 0.75 and 0.8 both fit; neither 0.5 nor 0.2 fits
        out, audit, _ = add_adjusted_returns(s, _pm("S", "2012-07-24", cands))
        assert out.loc[2, "ret"] == pytest.approx(-0.22)
        assert audit["applied"].tolist() == [False] and np.isnan(audit["factor"].iloc[0])


def test_price_matched_does_not_stack_on_a_listed_factor():
    s = _stock([750.0, 754.75, 157.1, 158.0], [745.0, 750.0, 754.75, 157.1], GRUH_DAYS)
    ev = pd.concat([_ev([("S", "2012-07-24", 0.2)]).assign(kind="fv_change", candidates=""),
                    _pm("S", "2012-07-24", "0.2;0.5")], ignore_index=True)
    out, audit, _ = add_adjusted_returns(s, ev)
    assert out.loc[2, "ret"] == pytest.approx(157.1 / (754.75 * 0.2) - 1)
    assert audit.set_index("source")["applied"].to_dict() == {"nse_corporate_action": True,
                                                              "nse_ca_price_matched": False}
