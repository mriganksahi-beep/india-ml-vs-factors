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

Not adjusted here, and reported: rights issues (price not fully stated),
demergers and schemes (ratio not in the text). Their residual effect shows up
in the return-suspect review.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import pandas as pd

_NUM = r"(\d+(?:\.\d+)?)"
BONUS = re.compile(rf"\bBONUS\b[^0-9]{{0,20}}{_NUM}\s*:\s*{_NUM}", re.I)
FV_CHANGE = re.compile(
    rf"\b(SPLIT|SUB-?DIVISION|CONSOLIDATION)\b.*?\bFR(?:O)?M\b[^0-9]{{0,15}}{_NUM}.*?\bTO\b[^0-9]{{0,15}}{_NUM}", re.I)
MENTIONS_PRICE_ACTION = re.compile(r"\b(BONUS|SPLIT|SUB-?DIVISION|CONSOLIDATION)\b", re.I)
NOT_ADJUSTED = re.compile(r"\b(RIGHTS|DEMERGER|SCHEME|ARRANGEMENT|AMALGAMATION)\b", re.I)


def parse_purpose(purpose: str) -> tuple[float | None, str]:
    """Return (factor, kind). factor is None when there is nothing to adjust or it cannot be read.

    kind is one of: "bonus", "fv_change", "bonus+fv_change", "not_price_action",
    "not_adjusted" (rights/demerger etc.), "unparsed" (mentions a split/bonus but
    the ratio could not be read: needs review).
    """
    text = " ".join(str(purpose).split())
    factor, kinds = 1.0, []
    m = BONUS.search(text)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if a > 0 and b > 0:
            factor *= b / (a + b)
            kinds.append("bonus")
    m = FV_CHANGE.search(text)
    if m:
        old, new = float(m.group(2)), float(m.group(3))
        if old > 0 and new > 0 and old != new:
            factor *= new / old
            kinds.append("fv_change")
    if kinds:
        return factor, "+".join(kinds)
    if MENTIONS_PRICE_ACTION.search(text):
        return None, "unparsed"
    if NOT_ADJUSTED.search(text):
        return None, "not_adjusted"
    return None, "not_price_action"


def read_bc_files(pr_dir: Path) -> pd.DataFrame:
    """Collect every Bc*.csv inside the PR zips: symbol, ex_date, purpose, source file."""
    frames = []
    for z in sorted(pr_dir.glob("*/PR*.zip")):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.lower().startswith("bc") and n.lower().endswith(".csv")]
            for n in names:
                raw = zf.read(n)
                if not raw.strip():
                    continue
                df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
                df.columns = [c.strip().upper() for c in df.columns]
                missing = {"SYMBOL", "EX_DT", "PURPOSE"} - set(df.columns)
                if missing:
                    raise ValueError(f"{z.name}/{n}: missing columns {sorted(missing)}")
                frames.append(pd.DataFrame({"symbol": df["SYMBOL"].str.strip().str.upper(),
                                            "ex_date": df["EX_DT"].str.strip(),
                                            "purpose": df["PURPOSE"].str.strip(),
                                            "source": z.name}))
    if not frames:
        raise ValueError(f"no Bc files found under {pr_dir}")
    out = pd.concat(frames, ignore_index=True)
    out["ex_date"] = pd.to_datetime(out["ex_date"], format="%d/%m/%Y", errors="coerce")
    return out


def build_events(bc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse purposes and de-duplicate into one row per (symbol, ex_date).

    Returns (events, review). events: symbol, ex_date, factor, kind, purpose,
    first_seen. review: rows needing a human look (unparsed purposes, missing
    ex-dates on price actions, conflicting factors for the same symbol and date).
    """
    parsed = bc.copy()
    res = parsed["purpose"].map(parse_purpose)
    parsed["factor"] = res.map(lambda t: t[0])
    parsed["kind"] = res.map(lambda t: t[1])

    review = []
    unparsed = parsed[parsed["kind"] == "unparsed"].drop_duplicates(["symbol", "purpose"])
    review.append(unparsed.assign(reason="price action text not understood"))
    actions = parsed[parsed["factor"].notna()]
    no_date = actions[actions["ex_date"].isna()].drop_duplicates(["symbol", "purpose"])
    review.append(no_date.assign(reason="no ex-date"))
    actions = actions[actions["ex_date"].notna()]

    grouped = actions.groupby(["symbol", "ex_date"])
    conflicts = grouped["factor"].transform(lambda s: s.round(6).nunique() > 1)
    review.append(actions[conflicts].drop_duplicates(["symbol", "ex_date", "purpose"])
                  .assign(reason="different factors for one ex-date"))
    clean = actions[~conflicts]
    events = (clean.sort_values("source")
              .groupby(["symbol", "ex_date"], as_index=False)
              .agg(factor=("factor", "first"), kind=("kind", "first"),
                   purpose=("purpose", "first"), first_seen=("source", "first")))
    review_df = pd.concat(review, ignore_index=True) if review else pd.DataFrame()
    return events, review_df
