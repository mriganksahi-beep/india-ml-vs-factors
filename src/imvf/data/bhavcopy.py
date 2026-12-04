"""NSE capital-market bhavcopy: where to find it and how to read it.

NSE publishes one end-of-day file per trading day covering every listed
security. Two formats exist over the sample period:

* legacy  ``cmDDMONYYYYbhav.csv.zip``  (columns SYMBOL, SERIES, OPEN, ...)
* UDiFF   ``BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip`` (TckrSymb, SctySrs, ...)
  introduced in July 2024.

Both are mapped to one schema (``SCHEMA``). Any missing column raises: a format
change must stop the pipeline, not silently produce NaNs.

Because the files list every security that traded that day, they include stocks
that were later delisted, merged or dropped from the index. That is the reason
this project uses them instead of a vendor price API.
"""
from __future__ import annotations

import io
import zipfile
from datetime import date

import pandas as pd

LEGACY_BASE = "https://archives.nseindia.com/content/historical/EQUITIES"
UDIFF_BASE = "https://nsearchives.nseindia.com/content/cm"

# Unified output schema, in order.
SCHEMA = [
    "date", "symbol", "series", "isin",
    "open", "high", "low", "close", "prev_close",
    "volume", "turnover_inr", "trades",
]

LEGACY_COLUMNS = {
    "TIMESTAMP": "date", "SYMBOL": "symbol", "SERIES": "series", "ISIN": "isin",
    "OPEN": "open", "HIGH": "high", "LOW": "low", "CLOSE": "close",
    "PREVCLOSE": "prev_close", "TOTTRDQTY": "volume", "TOTTRDVAL": "turnover_inr",
    "TOTALTRADES": "trades",
}

UDIFF_COLUMNS = {
    "TradDt": "date", "TckrSymb": "symbol", "SctySrs": "series", "ISIN": "isin",
    "OpnPric": "open", "HghPric": "high", "LwPric": "low", "ClsPric": "close",
    "PrvsClsgPric": "prev_close", "TtlTradgVol": "volume", "TtlTrfVal": "turnover_inr",
    "TtlNbOfTxsExctd": "trades",
}

_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
           "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def legacy_url(d: date) -> str:
    mon = _MONTHS[d.month - 1]
    return f"{LEGACY_BASE}/{d.year}/{mon}/cm{d.day:02d}{mon}{d.year}bhav.csv.zip"


def udiff_url(d: date) -> str:
    return f"{UDIFF_BASE}/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def candidate_urls(d: date) -> list[str]:
    """URLs to try for a date, most likely first.

    The exact cut-over date between formats is not hard-coded: around mid-2024
    both are tried and the fetch log records which one existed.
    """
    if d < date(2024, 6, 1):
        return [legacy_url(d)]
    if d > date(2024, 9, 30):
        return [udiff_url(d)]
    return [udiff_url(d), legacy_url(d)]


def _read_zipped_csv(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"expected exactly one CSV in archive, found {zf.namelist()}")
        with zf.open(csv_names[0]) as fh:
            return pd.read_csv(fh, dtype=str)


def _detect_format(columns: list[str]) -> str:
    cols = {c.strip() for c in columns}
    if {"SYMBOL", "SERIES", "PREVCLOSE"} <= cols:
        return "legacy"
    if {"TckrSymb", "SctySrs", "PrvsClsgPric"} <= cols:
        return "udiff"
    raise ValueError(f"unrecognised bhavcopy columns: {sorted(cols)[:20]}")


def parse_bhavcopy(raw: bytes, series: list[str]) -> pd.DataFrame:
    """Parse one zipped bhavcopy into the unified schema, keeping only ``series``.

    Raises on unknown formats, missing columns, unparseable numbers in kept rows,
    more than one trading date in the file, or duplicate (symbol, series) rows.
    """
    df = _read_zipped_csv(raw)
    df.columns = [c.strip() for c in df.columns]
    fmt = _detect_format(list(df.columns))
    mapping = LEGACY_COLUMNS if fmt == "legacy" else UDIFF_COLUMNS

    # Trade count and ISIN are not used by any calculation and are absent from
    # some older files; every other column is required.
    optional = {"TOTALTRADES", "ISIN", "TtlNbOfTxsExctd"}
    missing = [c for c in mapping if c not in df.columns and c not in optional]
    if missing:
        raise ValueError(f"{fmt} bhavcopy missing columns {missing}")
    for c in mapping:
        if c not in df.columns:
            df[c] = pd.NA

    if fmt == "udiff" and "FinInstrmTp" in df.columns:
        # The UDiFF CM file can carry non-equity instruments; keep equities only.
        df = df[df["FinInstrmTp"].str.strip() == "STK"]

    out = df[list(mapping)].rename(columns=mapping)
    for col in ("symbol", "series"):
        out[col] = out[col].str.strip()
    out["isin"] = out["isin"].astype("string").str.strip()
    out = out[out["series"].isin(series)].copy()

    for col in ["open", "high", "low", "close", "prev_close", "volume", "turnover_inr"]:
        out[col] = pd.to_numeric(out[col].str.strip(), errors="raise")
    out["trades"] = pd.to_numeric(out["trades"].astype("string").str.strip(), errors="coerce")

    out["date"] = pd.to_datetime(out["date"].str.strip(), format="mixed", dayfirst=False)
    n_dates = out["date"].nunique()
    if n_dates > 1:
        raise ValueError(f"bhavcopy contains {n_dates} trading dates")

    dup = out.duplicated(["symbol", "series"])
    if dup.any():
        raise ValueError(f"duplicate (symbol, series) rows: {out.loc[dup, 'symbol'].tolist()[:5]}")

    return out[SCHEMA].reset_index(drop=True)


def one_row_per_symbol(df: pd.DataFrame, series_priority: list[str]) -> pd.DataFrame:
    """Keep one row per (date, symbol), preferring series in the given order.

    A stock trades in one equity series at a time, but on the day it is moved
    between EQ and BE both rows can appear; the preferred series wins.
    """
    rank = {s: i for i, s in enumerate(series_priority)}
    ordered = df.assign(_r=df["series"].map(rank)).sort_values(["date", "symbol", "_r"])
    return ordered.drop_duplicates(["date", "symbol"]).drop(columns="_r").reset_index(drop=True)
