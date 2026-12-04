import pandas as pd
import pytest

from imvf.data.corporate_actions import build_events, parse_purpose


@pytest.mark.parametrize("text,factor,kind", [
    ("BONUS 1:1", 0.5, "bonus"),
    ("BONUS 3:2", 2 / 5, "bonus"),
    ("AGM/BONUS 1:2/DIV-RS 2 PER SHARE", 2 / 3, "bonus"),
    ("FV SPLIT FROM RS 10 TO RS 2", 0.2, "fv_change"),
    ("FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- PER SHARE TO RS 1/- PER SHARE", 0.1, "fv_change"),
    ("STOCK SPLIT FRM RS.10 TO RS.5", 0.5, "fv_change"),
    ("CONSOLIDATION OF SHARES FROM RS 1 TO RS 10", 10.0, "fv_change"),
    ("BONUS 1:1 AND FV SPLIT FROM RS 10 TO RS 5", 0.25, "bonus+fv_change"),
])
def test_price_actions(text, factor, kind):
    f, k = parse_purpose(text)
    assert f == pytest.approx(factor) and k == kind


@pytest.mark.parametrize("text,kind", [
    ("AGM/DIV-RS 1.50 PER SHARE", "not_price_action"),
    ("INTDIV - RS 15  PER SH", "not_price_action"),
    ("RIGHTS 1:10 @PRM RS 95/-", "not_adjusted"),
    ("DEMERGER", "not_adjusted"),
    ("BONUS ISSUE", "unparsed"),              # ratio missing: must be reviewed, not guessed
])
def test_non_adjusting_and_unreadable(text, kind):
    f, k = parse_purpose(text)
    assert f is None and k == kind


def _bc(rows):
    return pd.DataFrame(rows, columns=["symbol", "ex_date", "purpose", "source"]).assign(
        ex_date=lambda d: pd.to_datetime(d["ex_date"]))


def test_repeated_listings_collapse_to_one_event():
    bc = _bc([("RELIANCE", "2017-09-07", "BONUS 1:1", "PR010917.zip"),
              ("RELIANCE", "2017-09-07", "BONUS 1:1 ", "PR040917.zip"),
              ("ABC", "2017-09-07", "AGM/DIV-RS 2", "PR040917.zip")])
    events, review = build_events(bc)
    assert events[["symbol", "factor"]].values.tolist() == [["RELIANCE", 0.5]]
    assert events.loc[0, "first_seen"] == "PR010917.zip"
    assert review.empty


def test_conflicts_and_unreadable_go_to_review():
    bc = _bc([("X", "2019-01-10", "BONUS 1:1", "a"), ("X", "2019-01-10", "BONUS 1:2", "b"),
              ("Y", "2019-01-10", "BONUS ISSUE", "a")])
    events, review = build_events(bc)
    assert events.empty
    assert set(review["reason"]) == {"different factors for one ex-date", "price action text not understood"}
