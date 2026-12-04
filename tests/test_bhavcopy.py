import io
import zipfile
from datetime import date

import pandas as pd
import pytest

from imvf.data.bhavcopy import (SCHEMA, candidate_urls, legacy_url, one_row_per_symbol,
                                parse_bhavcopy, udiff_url)


def _zip(csv_text: str, name: str = "file.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, csv_text)
    return buf.getvalue()


LEGACY = """SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,
AAA,EQ,10,11,9,10.5,10.5,10,1000,10500,03-JAN-2012,50,INE000A01011,
BBB,BE,20,21,19,20,20,20.5,500,10000,03-JAN-2012,10,INE000B01011,
CCC,BL,5,5,5,5,5,5,100,500,03-JAN-2012,1,INE000C01011,
"""

UDIFF = """TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4
2024-08-01,2024-08-01,CM,NSE,STK,1,INE000A01011,AAA,EQ,,,,,AAA LTD,100,105,99,104,104,100,,104,,,2000,208000,70,F1,1,,,,,
2024-08-01,2024-08-01,CM,NSE,STK,2,INE000B01011,BBB,BZ,,,,,BBB LTD,20,20,19,19.5,19.5,20,,19.5,,,10,195,2,F1,1,,,,,
"""


def test_urls():
    assert legacy_url(date(2015, 2, 28)) == (
        "https://archives.nseindia.com/content/historical/EQUITIES/2015/FEB/cm28FEB2015bhav.csv.zip")
    assert udiff_url(date(2024, 8, 1)).endswith("BhavCopy_NSE_CM_0_0_0_20240801_F_0000.csv.zip")
    assert candidate_urls(date(2012, 1, 3)) == [legacy_url(date(2012, 1, 3))]
    assert len(candidate_urls(date(2024, 7, 10))) == 2  # around the format change both are tried


def test_parse_legacy_keeps_requested_series_only():
    df = parse_bhavcopy(_zip(LEGACY), series=["EQ", "BE", "BZ"])
    assert list(df.columns) == SCHEMA
    assert df["symbol"].tolist() == ["AAA", "BBB"]          # BL (block deals) dropped
    assert df["date"].unique().tolist() == [pd.Timestamp("2012-01-03")]
    assert df.loc[0, "prev_close"] == 10 and df.loc[0, "close"] == 10.5


def test_parse_udiff_maps_to_same_schema():
    df = parse_bhavcopy(_zip(UDIFF), series=["EQ", "BE", "BZ"])
    assert list(df.columns) == SCHEMA
    assert df.set_index("symbol").loc["AAA", "prev_close"] == 100
    assert df.set_index("symbol").loc["BBB", "series"] == "BZ"


def test_unknown_format_raises():
    with pytest.raises(ValueError, match="unrecognised"):
        parse_bhavcopy(_zip("A,B,C\n1,2,3\n"), series=["EQ"])


def test_missing_column_raises():
    broken = LEGACY.replace("TOTTRDVAL", "XX")
    with pytest.raises(ValueError, match="missing columns"):
        parse_bhavcopy(_zip(broken), series=["EQ"])


def test_two_dates_in_one_file_raises():
    two = LEGACY.replace("BBB,BE,20,21,19,20,20,20.5,500,10000,03-JAN-2012",
                         "BBB,BE,20,21,19,20,20,20.5,500,10000,04-JAN-2012")
    with pytest.raises(ValueError, match="trading dates"):
        parse_bhavcopy(_zip(two), series=["EQ", "BE"])


def test_one_row_per_symbol_prefers_eq():
    df = pd.DataFrame({"date": [pd.Timestamp("2012-01-03")] * 2, "symbol": ["X", "X"],
                       "series": ["BE", "EQ"], "close": [1.0, 2.0]})
    out = one_row_per_symbol(df, ["EQ", "BE", "BZ"])
    assert out["series"].tolist() == ["EQ"]


def test_old_legacy_file_without_trades_and_isin_parses():
    old = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,\nAAA,EQ,10,11,9,10.5,10.5,10,1000,10500,04-JAN-2010,\n"
    df = parse_bhavcopy(_zip(old), series=["EQ"])
    assert df.loc[0, "close"] == 10.5 and pd.isna(df.loc[0, "trades"]) and pd.isna(df.loc[0, "isin"])


def test_data_root_override(monkeypatch, tmp_path):
    from imvf.config import REPO_ROOT, repo_path
    monkeypatch.setenv("IMVF_DATA_ROOT", str(tmp_path))
    assert repo_path("data/raw/bhavcopy") == tmp_path / "raw" / "bhavcopy"
    assert repo_path("data/reference") == REPO_ROOT / "data" / "reference"   # committed files stay in the repo
