"""Extract Nifty 500 changes from NSE Indices press-release text.

Releases follow a stable pattern in recent years:

    These changes shall become effective from September 29, 2023 (close of September 28, 2023).
    ...
    b) Nifty 500
    The following companies are being excluded:
    Sr. No. Company Name Symbol
    1 Archean Chemical Industries Ltd. ACI
    The following companies are being included:
    ...

Older releases (CNX 500 era, before late 2015) and ad hoc notices (mergers,
revocations, tables with an "Index Name" column) vary. This parser handles the
standard pattern and *flags* anything else for manual review. Its output is a
draft; the committed events file is reviewed by hand, row by row, against the
linked PDF.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

INDEX_HEADER = re.compile(r"^\s*(?:[A-Za-z0-9]{1,2}[\).]\s*)?(?:S&P\s+)?(?:NIFTY|CNX)\s*500\s*$", re.I)
ANY_SECTION = re.compile(r"^\s*(?:[a-z0-9]{1,2}\)\s+\S|[A-Z]\.\s+\S)")
ROW = re.compile(r"^\s*\d+\s+(.+?)\s+([A-Z0-9][A-Z0-9&\-]{1,19})\s*[\*#]*\s*$")
EFFECTIVE = re.compile(r"effective\s+from\s+([A-Z][a-z]+\s+\d{1,2},\s*\d{4})", re.I)
MENTION = re.compile(r"\b(?:NIFTY|CNX)\s*500\b(?!\s*(?:Multicap|Value|Momentum|Quality|Equal|Ahimsa|LargeMidSmall|Shariah|Low|Flexicap|Healthcare))", re.I)
FILENAME_DATE = re.compile(r"ind_prs(\d{2})(\d{2})(\d{4})", re.I)


@dataclass
class ParsedRelease:
    effective_date: str | None
    events: list[tuple[str, str, str]] = field(default_factory=list)   # (symbol, action, company)
    flags: list[str] = field(default_factory=list)


def announcement_date_from_url(url: str) -> str | None:
    m = FILENAME_DATE.search(url)
    if not m:
        return None
    dd, mm, yyyy = m.groups()
    try:
        return datetime(int(yyyy), int(mm), int(dd)).strftime("%Y-%m-%d")
    except ValueError:
        return None


def parse_release_text(text: str) -> ParsedRelease:
    eff_dates = []
    for raw in EFFECTIVE.findall(text):
        try:
            normal = re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", raw))
            eff_dates.append(datetime.strptime(normal, "%B %d, %Y").strftime("%Y-%m-%d"))
        except ValueError:
            pass
    out = ParsedRelease(effective_date=eff_dates[0] if eff_dates else None)
    if len(set(eff_dates)) > 1:
        out.flags.append(f"several effective dates {sorted(set(eff_dates))}: check which applies to Nifty 500")
    if not eff_dates:
        out.flags.append("no effective date found")

    lines = text.splitlines()
    in_section, mode = False, None
    for line in lines:
        if INDEX_HEADER.match(line):
            in_section, mode = True, None
            continue
        if in_section and ANY_SECTION.match(line):
            in_section, mode = False, None
            continue
        if not in_section:
            continue
        low = line.lower()
        if "being excluded" in low or ("following compan" in low and "exclu" in low):
            mode = "exclude"
            continue
        if "being included" in low or ("following compan" in low and "inclu" in low):
            mode = "include"
            continue
        if "no change" in low or "no inclusion" in low or "no exclusion" in low:
            continue
        m = ROW.match(line)
        if m and mode:
            out.events.append((m.group(2), mode, m.group(1).strip()))
        elif mode and line.strip() and not line.lower().startswith("sr."):
            out.flags.append(f"unparsed line in Nifty 500 section: {line.strip()[:80]}")

    if MENTION.search(text) and not out.events:
        out.flags.append("mentions Nifty 500 but no events parsed (table layout, revocation or old format)")
    n_inc = sum(1 for _, a, _ in out.events if a == "include")
    n_exc = sum(1 for _, a, _ in out.events if a == "exclude")
    if n_inc != n_exc:
        out.flags.append(f"{n_inc} inclusions vs {n_exc} exclusions: an unbalanced change needs checking")
    return out
