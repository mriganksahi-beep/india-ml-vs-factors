"""Split, bonus and consolidation factors from NSE's corporate-action lists.

NSE's daily PR archive contains Bc<ddmmyy>.csv: upcoming book closures and
record dates with SYMBOL, EX_DT and a free-text PURPOSE, e.g.

    "BONUS 1:1"
    "FV SPLIT FROM RS 10 TO RS 2"  /  "FACE VALUE SPLIT (SUB-DIVISION) - FROM RS 10/- TO RS 2/-"
    "CONSOLIDATION OF SHARES FROM RS 1 TO RS 10"
    "AGM/DIV-RS 1.50 PER SHARE"            (dividend: not a price adjustment here)

Each action appears in several daily files before its ex-date, so the lists are
collected and de-duplicated.

Factor convention: the price a holder's position is worth per *new* share,
relative to the old share, so the pre-event close is multiplied by the factor:

* bonus a:b (a new shares for every b held)  -> b / (a + b)    (1:1 -> 0.5)
* face-value split from F_old to F_new        -> F_new / F_old  (10 -> 2: 0.2)
* consolidation from F_old to F_new           -> F_new / F_old  (1 -> 10: 10)

Demergers have no ratio in the text; they are returned with kind "demerger"
and handled in adjust.py (the ex-date price drop is treated as value passed to
holders). Not adjusted, and reported: rights issues (price not fully stated)
and other schemes. Their residual effect shows up in the return-suspect review.
"""
from __future__ import annotations

import re
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

_NUM = r"(\d+(?:\.\d+)?)"
# Purposes are matched with spaces removed, because NSE writes the same action as
# "FV SPLIT RS.10 TO RS.2", "FVSPLT FRM RS 10 TO RE 1" and "BON1:1/FVSPLTFRMRS5TORS2".
BONUS = re.compile(rf"BON(?:US)?(?:ISSUE)?[^0-9]{{0,6}}{_NUM}:{_NUM}")
FV_CHANGE = re.compile(
    rf"(?:FVSPLIT|FVSPLT|FVSPL|SPLIT|SPLT|SUB-?DIVISION|SUB-?DIV|CONSOLIDATION|CONSOL)"
    rf"[^0-9]{{0,40}}?{_NUM}[^0-9]{{0,12}}?TO[^0-9]{{0,6}}?{_NUM}")
MENTIONS_PRICE_ACTION = re.compile(r"BONUS|BON\d|SPLIT|SPLT|SUB-?DIV|CONSOL")
DEMERGER = re.compile(r"DE-?MERGER")
NOT_ADJUSTED = re.compile(r"RIGHTS|SCHEME|SCHME|ARRANGEMENT|ARRANGMNT|AMALGAMATION|ACQUISITION")


def _compact(purpose: str) -> str:
    return re.sub(r"\s+", "", str(purpose)).upper()


def parse_purpose(purpose: str) -> tuple[float | None, str]:
    """Return (factor, kind). factor is None when there is nothing to adjust or it cannot be read.

    kind is one of: "bonus", "fv_change", "bonus+fv_change", "demerger", "not_price_action",
    "not_adjusted" (rights/demerger etc.), "unparsed" (mentions a split/bonus but
    the ratio could not be read: needs review).
    """
    text = _compact(purpose)
    factor, kinds = 1.0, []
    m = BONUS.search(text)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if a > 0 and b > 0:
            factor *= b / (a + b)
            kinds.append("bonus")
    m = FV_CHANGE.search(text)
    if m:
        old, new = float(m.group(1)), float(m.group(2))
        if old > 0 and new > 0 and old != new:
            factor *= new / old
            kinds.append("fv_change")
    if kinds:
        return factor, "+".join(kinds)
    if DEMERGER.search(text):
        return None, "demerger"
    if MENTIONS_PRICE_ACTION.search(text):
        return None, "unparsed"
    if NOT_ADJUSTED.search(text):
        return None, "not_adjusted"
    return None, "not_price_action"


# NSE has written dates as 03/05/2016, 03-05-2016, 03-MAY-2016 and (from late 2025) 2016-05-03.
_DATE_OR_BLANK = re.compile(
    r"^\s*(\d{1,2}[/-](?:\d{1,2}|[A-Za-z]{3})[/-]\d{2,4}|\d{4}-\d{2}-\d{2})?\s*$")
_DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y", "%d/%m/%y", "%d-%m-%y", "%d-%b-%y", "%Y-%m-%d"]


def parse_nse_date(text: str) -> pd.Timestamp:
    """Parse one NSE date in any of the formats above; NaT if blank or unreadable."""
    t = str(text).strip()
    for fmt in _DATE_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(t, fmt))
        except ValueError:
            continue
    return pd.NaT
BC_HEADER = ["SERIES", "SYMBOL", "SECURITY", "RECORD_DT", "BC_STRT_DT", "BC_END_DT",
             "EX_DT", "ND_STRT_DT", "ND_END_DT", "PURPOSE"]


def split_bc_line(line: str) -> list[str] | None:
    """Split one Bc row whose SECURITY or PURPOSE may contain unquoted commas.

    Layout: SERIES, SYMBOL, SECURITY..., six date-or-blank fields, PURPOSE...
    The six date fields are located by pattern, so commas on either side of them
    are kept inside SECURITY and PURPOSE. Returns None if no such block exists.
    """
    f = line.rstrip("\r\n").split(",")
    if len(f) < 10:
        return None
    for i in range(3, len(f) - 6):
        if all(_DATE_OR_BLANK.match(x) for x in f[i:i + 6]):
            return [f[0], f[1], ",".join(f[2:i]), *f[i:i + 6], ",".join(f[i + 6:])]
    return None


def read_bc_csv(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Read one Bc file. Returns (rows, lines that could not be aligned).

    Unaligned lines are returned, not dropped silently: the caller writes them to
    a review file and prints how many there were.
    """
    lines = raw.decode("latin-1").splitlines()
    header = [h.strip().upper() for h in lines[0].split(",")]
    if header[:10] != BC_HEADER:
        raise ValueError(f"unexpected Bc header {header}")
    rows, bad = [], []
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = split_bc_line(line)
        if parts is None:
            bad.append(line.strip())
            continue
        rows.append([x.strip() for x in parts])
    return pd.DataFrame(rows, columns=BC_HEADER), bad


def read_bc_files(pr_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect every Bc*.csv inside the PR zips.

    Returns (rows, unaligned): rows has symbol, ex_date, purpose, source;
    unaligned lists lines whose fields could not be located, with their file.
    """
    frames, unaligned = [], []
    for z in sorted(pr_dir.glob("*/PR*.zip")):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.lower().startswith("bc") and n.lower().endswith(".csv")]
            for n in names:
                raw = zf.read(n)
                if not raw.strip():
                    continue
                try:
                    df, bad = read_bc_csv(raw)
                except ValueError as exc:
                    raise ValueError(f"{z.name}/{n}: {exc}") from exc
                unaligned += [{"source": z.name, "line": b} for b in bad]
                frames.append(pd.DataFrame({"symbol": df["SYMBOL"].str.strip().str.upper(),
                                            "ex_date": df["EX_DT"].str.strip(),
                                            "purpose": df["PURPOSE"].str.strip(),
                                            "source": z.name}))
    if not frames:
        raise ValueError(f"no Bc files found under {pr_dir}")
    out = pd.concat(frames, ignore_index=True)
    out["ex_date"] = out["ex_date"].map(parse_nse_date)
    return out, pd.DataFrame(unaligned, columns=["source", "line"])


def build_events(bc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse purposes and de-duplicate into one row per (symbol, ex_date).

    Returns (events, review). events: symbol, ex_date, factor, kind, purpose,
    first_seen. review: rows needing a human look (unparsed purposes, missing
    ex-dates on price actions, conflicting factors for the same symbol and date).
    """
    parsed = bc.copy()
    res = parsed["purpose"].map(parse_purpose)
    parsed["factor"] = res.map(lambda t: t[0]).astype(float)   # None -> NaN
    parsed["kind"] = res.map(lambda t: t[1])

    review = []
    unparsed = parsed[parsed["kind"] == "unparsed"].drop_duplicates(["symbol", "purpose"])
    review.append(unparsed.assign(reason="price action text not understood"))
    actions = parsed[parsed["factor"].notna() | (parsed["kind"] == "demerger")]
    no_date = actions[actions["ex_date"].isna()].drop_duplicates(["symbol", "purpose"])
    review.append(no_date.assign(reason="no ex-date"))
    actions = actions[actions["ex_date"].notna()]

    grouped = actions.groupby(["symbol", "ex_date"])
    conflicts = grouped["factor"].transform(lambda s: s.round(6).nunique(dropna=False) > 1)
    review.append(actions[conflicts].drop_duplicates(["symbol", "ex_date", "purpose"])
                  .assign(reason="different factors for one ex-date"))
    clean = actions[~conflicts]
    events = (clean.sort_values("source")
              .groupby(["symbol", "ex_date"], as_index=False)
              .agg(factor=("factor", "first"), kind=("kind", "first"),
                   purpose=("purpose", "first"), first_seen=("source", "first")))
    review_df = pd.concat(review, ignore_index=True) if review else pd.DataFrame()
    return events, review_df
