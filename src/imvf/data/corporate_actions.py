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
holders). Not adjusted, and reported: rights issues (price not fully stated),
bonus debentures / bonus preference shares (no change in the equity share
count) and other schemes. Their residual effect shows up in the return-suspect
review.

Two cases are resolved against prices instead of text alone (kind
"price_matched", with a short list of candidate factors; adjust.py applies the
one candidate that matches the ex-date price move, or none):

* truncated text, e.g. "FV SPLIT FROM RS10 TO RS" or "AGM/DIV-RS 29.50/BONUS";
* one ex-date listed with two readings of the same action, e.g.
  "FV SPLIT FRM RS10 TO RS5" in one file and "... TO RS2" in a later one.

A bonus and a split listed as two rows for the same ex-date are combined
(e.g. Bajaj Finserv 2022: "BONUS 1:1" and "FV SPLT FRM RS 5 TO RE 1" -> 0.1).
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
# "SPL" alone is NSE shorthand for split ("BON 1:1/SPL RS10 TO RS2"), but "SPL DIV" /
# "SPLDV" is a special dividend, hence the look-ahead. Every split pattern also
# needs "<number> TO <number>", which a dividend text does not have. A bare "FV" is
# not a split word: "PART REDM FV 600 TO 200" is a bond redemption.
_FV_WORDS = (r"(?:FVSPLIT|FVSPLT|FVSPL|FVS|SPLIT|SPLT|SPL(?!D)|SUB-?DIVISION|SUB-?DIV"
             r"|CONSOLIDATION|CONSOL)")
FV_CHANGE = re.compile(rf"{_FV_WORDS}[^0-9]{{0,40}}?{_NUM}[^0-9]{{0,12}}?TO[^0-9]{{0,6}}?{_NUM}")
# Text cut off after the old face value: "FV SPLIT FROM RS10 TO RS", "FV SPLT FRM RS 10/- TO RS"
FV_TRUNCATED = re.compile(rf"{_FV_WORDS}[^0-9]{{0,40}}?{_NUM}[^0-9]{{0,12}}?TO[^0-9]*$")
# "BONUS" with no ratio anywhere after it: "AGM/DIV-RS 29.50/BONUS"
BONUS_NO_RATIO = re.compile(r"BON(?:US)?(?!.*\d:\d)")
# Bonus debentures, preference shares and DVR shares do not change the ordinary share count.
BONUS_NOT_EQUITY = re.compile(r"BON(?:US)?[^0-9]{0,6}(?:DEB|NCRPS|NCD|PREF|RPS)|BON(?:US)?\d*DVR")
MENTIONS_PRICE_ACTION = re.compile(r"BONUS|BON\d|SPLIT|SPLT|SPL(?!D)|FVS|SUB-?DIV|CONSOL")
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
    if BONUS_NOT_EQUITY.search(text):
        return None, "not_adjusted"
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
    if "fv_change" not in kinds and FV_TRUNCATED.search(text):
        return None, "unparsed"         # e.g. "BON1:1/FVSPLTFRMRS5TORS": split ratio cut off
    if kinds:
        return factor, "+".join(kinds)
    if DEMERGER.search(text):
        return None, "demerger"
    if MENTIONS_PRICE_ACTION.search(text):
        return None, "unparsed"
    if NOT_ADJUSTED.search(text):
        return None, "not_adjusted"
    return None, "not_price_action"


# Face values in use on NSE, and common bonus ratios (a new shares for b held).
STANDARD_FACE_VALUES = (10.0, 5.0, 2.0, 1.0)
STANDARD_BONUS_RATIOS = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (4, 1), (1, 5),
                         (2, 3), (3, 2), (3, 4), (1, 10))


def candidate_factors(purpose: str) -> list[float]:
    """Possible factors for a price-action text whose ratio is cut off; [] if none apply.

    Only used for texts parse_purpose calls "unparsed". The ex-date price move
    picks among them in adjust.py; with no clear match nothing is applied.
    """
    text = _compact(purpose)
    m = FV_TRUNCATED.search(text)
    if m:
        old = float(m.group(1))
        if old not in STANDARD_FACE_VALUES:      # e.g. ETF units with a face value of 126.18
            return []
        b = BONUS.search(text)
        bonus = float(b.group(2)) / (float(b.group(1)) + float(b.group(2))) if b else 1.0
        return [bonus * new / old for new in STANDARD_FACE_VALUES if new < old]
    if BONUS_NO_RATIO.search(text) and not BONUS_NOT_EQUITY.search(text):
        return [b / (a + b) for a, b in STANDARD_BONUS_RATIOS]
    return []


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


def _format_candidates(values) -> str:
    return ";".join(f"{v:.6g}" for v in sorted(set(round(float(v), 6) for v in values)))


def _components(purpose: str, kind: str) -> list[float]:
    """The bonus or the split factor inside a combined purpose text."""
    text = _compact(purpose)
    if kind == "bonus":
        m = BONUS.search(text)
        return [float(m.group(2)) / (float(m.group(1)) + float(m.group(2)))] if m else []
    m = FV_CHANGE.search(text)
    return [float(m.group(2)) / float(m.group(1))] if m else []


def _resolve_same_day(group: pd.DataFrame) -> dict:
    """One event from all factor rows listed for one symbol and ex-date.

    * one distinct (factor, kind): that factor;
    * a combined bonus+split row listed next to its own parts: the combined row;
    * distinct kinds that do not overlap (a bonus row and a split row): their product;
    * otherwise (two readings of the same action): kind "price_matched" with the
      distinct factors as candidates.
    """
    distinct = group.drop_duplicates(["factor_r", "kind"]).sort_values("source")
    first_seen = group["source"].min()
    if len(distinct) == 1:
        r = distinct.iloc[0]
        return {"factor": r["factor"], "kind": r["kind"], "purpose": r["purpose"],
                "first_seen": first_seen, "candidates": ""}
    # A combined row ("BON 2:1/FVSPLIT RS2TORE1") listed next to its own parts
    # ("BONUS 2:1", "FVSPLT FRM RS 2 TO RE 1") is one action: keep the combined row.
    combined = distinct[distinct["kind"] == "bonus+fv_change"]
    singles = distinct[distinct["kind"] != "bonus+fv_change"]
    if len(combined) == 1 and len(singles) and all(
            any(abs(f - c) < 1e-6 for c in _components(combined["purpose"].iloc[0], k))
            for f, k in zip(singles["factor"], singles["kind"])):
        r = combined.iloc[0]
        return {"factor": r["factor"], "kind": r["kind"], "purpose": " | ".join(distinct["purpose"]),
                "first_seen": first_seen, "candidates": ""}
    parts = [set(k.split("+")) for k in distinct["kind"]]
    disjoint = sum(len(p) for p in parts) == len(set().union(*parts))
    if disjoint:
        kind = "+".join(k for k in ("bonus", "fv_change") if any(k in q for q in parts))
        return {"factor": float(distinct["factor"].prod()), "kind": kind,
                "purpose": " | ".join(distinct["purpose"]), "first_seen": first_seen, "candidates": ""}
    return {"factor": float("nan"), "kind": "price_matched", "purpose": " | ".join(distinct["purpose"]),
            "first_seen": first_seen, "candidates": _format_candidates(distinct["factor"])}


def build_events(bc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse purposes and reduce to one event per (symbol, ex_date, demerger or not).

    Returns (events, review). events: symbol, ex_date, factor, kind, purpose,
    first_seen, candidates (";"-separated, only for kind "price_matched").
    review: rows a human should look at, with a reason. Rows whose factor will
    be chosen from prices are listed there too, so every non-text decision is visible.
    """
    parsed = bc.copy()
    res = parsed["purpose"].map(parse_purpose)
    parsed["factor"] = res.map(lambda t: t[0]).astype(float)   # None -> NaN
    parsed["kind"] = res.map(lambda t: t[1])

    review = []
    unparsed = parsed[parsed["kind"] == "unparsed"].copy()
    unparsed["cands"] = unparsed["purpose"].map(candidate_factors)
    has_cands = unparsed["cands"].map(len) > 0
    review.append(unparsed[~has_cands].drop_duplicates(["symbol", "purpose"]).drop(columns="cands")
                  .assign(reason="price action text not understood"))

    actions = parsed[parsed["factor"].notna() | (parsed["kind"] == "demerger")]
    truncated = unparsed[has_cands]
    no_date = pd.concat([actions[actions["ex_date"].isna()], truncated[truncated["ex_date"].isna()]
                         .drop(columns="cands")]).drop_duplicates(["symbol", "purpose"])
    review.append(no_date.assign(reason="no ex-date"))
    actions = actions[actions["ex_date"].notna()]
    truncated = truncated[truncated["ex_date"].notna()]

    out = []
    demergers = actions[actions["kind"] == "demerger"].sort_values("source")
    for (sym, day), g in demergers.groupby(["symbol", "ex_date"]):
        out.append({"symbol": sym, "ex_date": day, "factor": float("nan"), "kind": "demerger",
                    "purpose": g["purpose"].iloc[0], "first_seen": g["source"].min(), "candidates": ""})

    factors = actions[actions["kind"] != "demerger"].assign(factor_r=lambda d: d["factor"].round(6))
    conflict_keys = set()
    for (sym, day), g in factors.groupby(["symbol", "ex_date"]):
        ev = _resolve_same_day(g)
        if ev["kind"] == "price_matched":
            conflict_keys.add((sym, day))
        out.append({"symbol": sym, "ex_date": day, **ev})
    if conflict_keys:
        mask = [(s_, d_) in conflict_keys for s_, d_ in zip(factors["symbol"], factors["ex_date"])]
        review.append(factors[mask].drop_duplicates(["symbol", "ex_date", "purpose"]).drop(columns="factor_r")
                      .assign(reason="different readings of one action: factor chosen from price"))

    have_text_factor = {(e["symbol"], e["ex_date"]) for e in out if e["kind"] != "demerger"}
    for (sym, day), g in truncated.groupby(["symbol", "ex_date"]):
        if (sym, day) in have_text_factor:      # a complete listing of the same action exists
            continue
        cands = [c for lst in g["cands"] for c in lst]
        out.append({"symbol": sym, "ex_date": day, "factor": float("nan"), "kind": "price_matched",
                    "purpose": g["purpose"].iloc[0], "first_seen": g["source"].min(),
                    "candidates": _format_candidates(cands)})
        review.append(g.drop(columns="cands").drop_duplicates(["symbol", "purpose"])
                      .assign(reason="text cut off: factor chosen from price"))

    cols = ["symbol", "ex_date", "factor", "kind", "purpose", "first_seen", "candidates"]
    events = pd.DataFrame(out, columns=cols).sort_values(["symbol", "ex_date"]).reset_index(drop=True)
    events["factor"] = events["factor"].astype(float)
    review_df = pd.concat(review, ignore_index=True) if review else pd.DataFrame()
    return events, review_df


def load_manual_events(path: Path) -> pd.DataFrame:
    """Hand-checked corporate actions missing from (or garbled in) NSE's Bc lists.

    Columns: symbol, ex_date, kind, factor, source_url, note. Each row cites a
    public source. kind is one of bonus, fv_change, bonus+fv_change,
    special_dividend (factor given) or demerger (factor blank). A manual row
    replaces any NSE-list event for the same symbol and ex-date.
    """
    m = pd.read_csv(path, dtype={"symbol": str, "kind": str, "source_url": str, "note": str},
                    comment="#")
    need = ["symbol", "ex_date", "kind", "factor", "source_url", "note"]
    missing = [c for c in need if c not in m.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    m["ex_date"] = pd.to_datetime(m["ex_date"], format="%Y-%m-%d")
    m["factor"] = m["factor"].astype(float)
    allowed = {"bonus", "fv_change", "bonus+fv_change", "special_dividend", "demerger"}
    bad = m[~m["kind"].isin(allowed)]
    if len(bad):
        raise ValueError(f"{path}: unknown kind in {bad.to_dict('records')}")
    needs_factor = m["kind"] != "demerger"
    if m.loc[needs_factor, "factor"].isna().any() or not m.loc[needs_factor, "factor"].between(0, 100).all():
        raise ValueError(f"{path}: factor missing or out of range")
    if m["source_url"].isna().any() or not m["source_url"].str.startswith("http").all():
        raise ValueError(f"{path}: every row needs a source_url")
    if m.duplicated(["symbol", "ex_date"]).any():
        raise ValueError(f"{path}: duplicate symbol/ex_date rows")
    return m[need]


def merge_manual_events(events: pd.DataFrame, manual: pd.DataFrame, key: str = "symbol") -> pd.DataFrame:
    """Replace NSE-list events by manual rows with the same ``key`` and ex-date; add the rest.

    Use key="stock_id" once both tables carry it, so a manual row also replaces an
    NSE row filed under the stock's older symbol.
    """
    keys = set(zip(manual[key], manual["ex_date"]))
    kept = events[[k not in keys for k in zip(events[key], events["ex_date"])]]
    add = manual.assign(purpose=manual["note"], first_seen="manual:" + manual["source_url"], candidates="")
    return (pd.concat([kept, add[events.columns]], ignore_index=True)
            .sort_values(["symbol", "ex_date"]).reset_index(drop=True))
