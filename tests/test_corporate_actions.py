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
    ("SCHEME OF AMALGAMATION", "not_adjusted"),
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


def test_bc_rows_with_unquoted_commas():
    from imvf.data.corporate_actions import read_bc_csv
    raw = ("SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
           "EQ,ABC,Abc Ltd,01/02/2019,,,31/01/2019,,,BONUS 1:1\n"
           "EQ,XYZ,Xyz Industries, Ltd,,05/03/2019,10/03/2019,04/03/2019,,,AGM/DIV-RS 2, BONUS 1:2\n"
           "EQ,QRS,Qrs Ltd,12/06/2020,,,11/06/2020,,,FV SPLIT FROM RS 10, TO RS 2\n").encode()
    df, bad = read_bc_csv(raw)
    assert bad == []
    assert df["SECURITY"].tolist() == ["Abc Ltd", "Xyz Industries, Ltd", "Qrs Ltd"]
    assert df["EX_DT"].tolist() == ["31/01/2019", "04/03/2019", "11/06/2020"]
    assert df["PURPOSE"].tolist()[1] == "AGM/DIV-RS 2, BONUS 1:2"
    assert parse_purpose(df["PURPOSE"][2])[0] == pytest.approx(0.2)


def test_demerger_is_kept_as_an_event():
    assert parse_purpose("DEMERGER")[1] == "demerger"
    assert parse_purpose("SCHEME OF ARRANGEMENT - DE-MERGER")[1] == "demerger"
    events, _ = build_events(_bc([("RAYMOND", "2025-05-14", "DEMERGER", "a")]))
    assert events["kind"].tolist() == ["demerger"] and events["factor"].isna().all()


def test_dash_and_month_name_dates_and_unalignable_lines():
    from imvf.data.corporate_actions import parse_nse_date, read_bc_csv
    raw = ("SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
           "BE,DISHMAN,DISHMAN PHARMA & CHEM LTD,03-05-2016, , ,02-05-2016, , ,BONUS 1:1                \n"
           "EQ,OLD,Old Ltd,,10-MAR-2011,12-MAR-2011,08-MAR-2011,,,BONUS 1:2\n"
           "EQ,BROKEN,this line has no date block\n").encode()
    df, bad = read_bc_csv(raw)
    assert df["SYMBOL"].tolist() == ["DISHMAN", "OLD"]
    assert bad == ["EQ,BROKEN,this line has no date block"]
    assert parse_nse_date(df["EX_DT"][0]) == pd.Timestamp("2016-05-02")
    assert parse_nse_date(df["EX_DT"][1]) == pd.Timestamp("2011-03-08")
    assert pd.isna(parse_nse_date(" "))
