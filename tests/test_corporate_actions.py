import numpy as np
import pandas as pd
import pytest

from imvf.data.corporate_actions import (build_events, candidate_factors, load_manual_events,
                                         merge_manual_events, parse_purpose)


@pytest.mark.parametrize("text,factor,kind", [
    ("BONUS 1:1", 0.5, "bonus"),
    ("BONUS 3:2", 2 / 5, "bonus"),
    ("AGM/BONUS 1:2/DIV-RS 2 PER SHARE", 2 / 3, "bonus"),
    ("FV SPLIT FROM RS 10 TO RS 2", 0.2, "fv_change"),
    ("FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- PER SHARE TO RS 1/- PER SHARE", 0.1, "fv_change"),
    ("STOCK SPLIT FRM RS.10 TO RS.5", 0.5, "fv_change"),
    # wordings seen in NSE's Bc files
    ("FVSPLT FRM RS 10 TO RS 2", 0.2, "fv_change"),            # IRCTC 2021
    ("FV SPLIT RS.10 TO RS.2", 0.2, "fv_change"),
    ("FVSPLT FRM RS 10 TO RE 1", 0.1, "fv_change"),
    ("FV SPLIT RS.2/- TO RE.1/-", 0.5, "fv_change"),
    ("FV SPLT FRM RS 10 TO 2", 0.2, "fv_change"),
    ("FV SPLT FRM RS 10TO RS 2", 0.2, "fv_change"),
    ("FV SPLT-FRM-RS 10 TO RS 5", 0.5, "fv_change"),
    ("SUB DIV FRM RS 10 TO RS 2", 0.2, "fv_change"),
    ("CONSOLIDATION RE1 TO RS10", 10.0, "fv_change"),
    ("DIV-2.50/FV SPL RS10TORS2", 0.2, "fv_change"),
    ("BON1:1/FVSPLTFRMRS5TORS2", 0.2, "bonus+fv_change"),
    ("BON 1:3/SPLIT RS.10TORS.5", 0.375, "bonus+fv_change"),
    ("BONUS 1:1/FV SPL 10 TO 2", 0.1, "bonus+fv_change"),
    ("CONSOLIDATION OF SHARES FROM RS 1 TO RS 10", 10.0, "fv_change"),
    ("BONUS 1:1 AND FV SPLIT FROM RS 10 TO RS 5", 0.25, "bonus+fv_change"),
    ("BON 1:1/SPL RS10 TO RS2", 0.1, "bonus+fv_change"),        # Hindustan Zinc 2011
    ("FVS RS.5TORE.1", 0.2, "fv_change"),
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
    ("SPLIT- 5 WRNT : 1 WRNT", "unparsed"),   # warrants, no face values: review
    ("PART REDM FV 600 TO 200", "not_price_action"),   # bond partial redemption, not a split
    ("PART REDM 40% FV RS.1000", "not_price_action"),
    ("SCHEME OF ARRANGEMENT", "not_adjusted"),
    ("SCH OF AGMT- BONUS DEB1:1", "not_adjusted"),       # Britannia 2010: bonus debentures
    ("SCH AGMT-BONUS DEBT1:1", "not_adjusted"),          # Britannia 2021
    ("SCH AGMT-BONUS NCRPS 4:1", "not_adjusted"),        # TVS Motor 2025: preference shares
    ("SPL DIV RS 10", "not_price_action"),
    ("SPLDV-RS 5 TO BE PAID", "not_price_action"),
    ("BONUS 1 DVR : 10 EQ SHARE", "not_adjusted"),       # Gujarat NRE 2010: DVR shares
    ("BON1:1/FVSPLTFRMRS5TORS", "unparsed"),             # split ratio cut off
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


def test_two_readings_of_one_action_are_left_to_prices():
    # Like GRUH, July 2012: one file says split 10 -> 5, a later one 10 -> 2.
    bc = _bc([("GRUH", "2012-07-24", "FV SPLIT FRM RS10 TO RS5", "PR260612.zip"),
              ("GRUH", "2012-07-24", "FV SPLIT FRM RS10 TO RS2", "PR020712.zip"),
              ("Y", "2019-01-10", "BONUS SHARES", "a")])
    events, review = build_events(bc)
    gruh = events[events["symbol"] == "GRUH"].iloc[0]
    assert gruh["kind"] == "price_matched" and np.isnan(gruh["factor"])
    assert gruh["candidates"] == "0.2;0.5"
    assert set(review["reason"]) == {"different readings of one action: factor chosen from price",
                                     "text cut off: factor chosen from price"}


def test_bonus_and_split_listed_as_two_rows_are_combined():
    # Bajaj Finserv, Sept 2022, and Bajaj Finance, June 2025.
    bc = _bc([("BAJAJFINSV", "2022-09-13", "BONUS 1:1", "PR050922.zip"),
              ("BAJAJFINSV", "2022-09-13", "FV SPLT FRM RS 5 TO RE 1", "PR050922.zip"),
              ("BAJFINANCE", "2025-06-16", "FV SPLT FRM RS 2 TO RE 1", "PR100625.zip"),
              ("BAJFINANCE", "2025-06-16", "BONUS 4:1", "PR100625.zip"),
              ("BAJFINANCE", "2025-06-16", "BONUS 4:1", "PR110625.zip")])
    events, review = build_events(bc)
    got = dict(zip(events["symbol"], events["factor"]))
    assert got == pytest.approx({"BAJAJFINSV": 0.1, "BAJFINANCE": 0.1})
    assert set(events["kind"]) == {"bonus+fv_change"}
    assert review.empty


def test_combined_row_listed_with_its_parts_is_one_action():
    # Shrenik, Oct 2020: the combined text and both parts, in different files.
    bc = _bc([("SHRENIK", "2020-10-08", "BON 2:1/FVSPLIT RS2TORE1", "a"),
              ("SHRENIK", "2020-10-08", "BONUS 2:1", "b"),
              ("SHRENIK", "2020-10-08", "FVSPLT FRM RS 2 TO RE 1", "c")])
    events, review = build_events(bc)
    assert events[["kind", "factor"]].values.tolist() == [["bonus+fv_change", pytest.approx(1 / 6)]]
    assert review.empty


def test_unreadable_text_without_candidates_goes_to_review():
    bc = _bc([("Y", "2019-01-10", "SUB-DIVISION OF SHARES", "a")])
    events, review = build_events(bc)
    assert events.empty
    assert review["reason"].tolist() == ["price action text not understood"]


def test_truncated_text_is_ignored_when_a_complete_listing_exists():
    bc = _bc([("KSCL", "2014-01-27", "FV SPLIT FROM RS10 TO RS", "PR140114.zip"),
              ("KSCL", "2014-01-27", "FV SPLIT FROM RS10 TO RS2", "PR150114.zip")])
    events, review = build_events(bc)
    assert events[["kind", "factor"]].values.tolist() == [["fv_change", 0.2]]


@pytest.mark.parametrize("text, cands", [
    ("FV SPLIT FROM RS10 TO RS", [0.5, 0.2, 0.1]),                # KSCL 2014
    ("FV SPLT FRM RS 10/- TO RS", [0.5, 0.2, 0.1]),               # CONCOR 2018
    ("FV SPLT FRM RS 5 TO", [0.4, 0.2]),
    ("AGM/DIV-RS 29.50/BONUS", None),                            # Infosys 2015: bonus grid
    ("AGM/DIV-RS 29.50", []),
    ("BON1:1/FVSPLTFRMRS5TORS", [0.2, 0.1]),                     # bonus x cut-off split
    ("FV SPLT FRM RS 177.27 TO", []),                            # ETF units: no standard values
    ("SCH OF AGMT- BONUS DEB1:1", []),
])
def test_candidate_factors(text, cands):
    got = candidate_factors(text)
    if cands is None:
        assert 0.5 in [round(x, 6) for x in got] and len(got) == 12
    else:
        assert got == pytest.approx(cands)


def _manual(tmp_path, body):
    f = tmp_path / "m.csv"
    f.write_text("# comment line\nsymbol,ex_date,kind,factor,source_url,note\n" + body)
    return f


def test_manual_events_replace_and_add(tmp_path):
    m = load_manual_events(_manual(tmp_path,
        "SHRIRAMFIN,2025-01-10,fv_change,0.2,https://x/a.pdf,split\n"
        "IIFL,2019-05-30,demerger,,https://x/b.pdf,demerger\n"))
    events = pd.DataFrame({"symbol": ["SHRIRAMFIN", "ABC"], "ex_date": pd.to_datetime(["2025-01-10", "2020-01-01"]),
                           "factor": [0.5, 0.5], "kind": ["bonus", "bonus"], "purpose": ["?", "BONUS 1:1"],
                           "first_seen": ["a", "a"], "candidates": ["", ""]})
    out = merge_manual_events(events, m)
    assert out[["symbol", "kind"]].values.tolist() == [["ABC", "bonus"], ["IIFL", "demerger"],
                                                       ["SHRIRAMFIN", "fv_change"]]
    assert out.loc[out["symbol"] == "SHRIRAMFIN", "factor"].item() == 0.2
    assert out["first_seen"].str.startswith("manual:").sum() == 2


@pytest.mark.parametrize("body", [
    "X,2020-01-01,bonus,,https://x,missing factor\n",
    "X,2020-01-01,bonus,0.5,,no source\n",
    "X,2020-01-01,rights,0.9,https://x,unknown kind\n",
    "X,2020-01-01,bonus,0.5,https://x,a\nX,2020-01-01,bonus,0.5,https://x,b\n",
])
def test_manual_events_are_validated(tmp_path, body):
    with pytest.raises(ValueError):
        load_manual_events(_manual(tmp_path, body))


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


def test_demerger_wordings_and_iso_dates():
    from imvf.data.corporate_actions import parse_nse_date, read_bc_csv
    for text in ["DEMERGER", "SCHEME OF DEMERGER", "MERGER/DEMERGER", "SCH OF ARRANGMNT/DEMERGER", "CAP RED/DEMERGER"]:
        assert parse_purpose(text)[1] == "demerger", text
    raw = ("SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
           "EQ,VEDL,Vedanta Limited,2026-05-01,,,2026-04-30,,,DEMERGER\n").encode()
    df, bad = read_bc_csv(raw)
    assert bad == [] and parse_nse_date(df["EX_DT"][0]) == pd.Timestamp("2026-04-30")
