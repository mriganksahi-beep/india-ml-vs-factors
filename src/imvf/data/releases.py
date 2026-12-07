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

# "b) Nifty 500", "3) S&P CNX 500 Index", "(1) CNX 500 Index:", "1) NIFTY 500 Index"
INDEX_HEADER = re.compile(
    r"^\s*(?:\(?[A-Za-z0-9]{1,2}[\).]\s*)?(?:S&P\s+)?(?:NIFTY|CNX)\s*500(?:\s+Index)?\s*:?\s*$", re.I)
# Start of any section: "b) Nifty 500", "(2) CNX Nifty", "B. Replacements", "5. CNX Midcap index:"
ANY_SECTION = re.compile(r"^\s*(?:\(?[a-z0-9]{1,2}\)\s+\S|[A-Z]\.\s+\S|\d{1,2}\.\s+[A-Za-z])")
_DATE = r"[A-Z][a-z]+\s+\d{1,2},\s*\d{4}"
# Older releases add a per-row effective date: "1 Zuari Industries Limited ZUARIAGRO April 9, 2012"
ROW = re.compile(rf"^\s*\d+\s+(.+?)\s+([A-Z0-9][A-Z0-9&\-]{{1,19}})\s*[\*#]*\s*(?:({_DATE})\s*)?$")
# Table furniture that is not a row: "Sr.", "No.", "Sr. No. Company Name Symbol", page numbers
FURNITURE = re.compile(r"^\s*(?:sr\.?(?:\s*no\.?)?|no\.|(?:sr\.?\s*no\.?\s*)?(?:company|scrip)\s+name.*|\d{1,2}|page\s+\d+|place\s*:.*|date\s*:.*)\s*$",
                       re.I)
# "effective from March 28, 2014", "Replacements effective March 24, 2015", "w.e.f. March 27, 2020"
EFFECTIVE = re.compile(r"(?:effective(?:\s+from)?|w\.e\.f\.?)\s+([A-Z][a-z]+\s+\d{1,2},\s*\d{4})", re.I)
MENTION = re.compile(r"\b(?:NIFTY|CNX)\s*500\b(?!\s*(?:Multicap|Value|Momentum|Quality|Equal|Ahimsa|LargeMidSmall|Shariah|Low|Flexicap|Healthcare))", re.I)
# "... DVR (Symbol: TATAMTRDVR) shall be excluded from the following indices:" + a list of index names
LISTED_INDICES = re.compile(
    r"\(Symbol:\s*([A-Z0-9][A-Z0-9&\-]{1,19})\)\s*shall\s+be\s+(excluded|included)\s+(?:from|in)\s+"
    r"the\s+following\s+indices", re.I)
INDEX_NAME_ROW = re.compile(r"^\s*\d+\s+(?:S&P\s+)?(?:NIFTY|CNX)\s*500(?:\s+Index)?\s*$", re.I)
FILENAME_DATE = re.compile(r"ind_prs(\d{2})(\d{2})(\d{4})", re.I)


@dataclass
class ParsedRelease:
    effective_date: str | None
    events: list[tuple[str, str, str]] = field(default_factory=list)   # (symbol, action, company)
    flags: list[str] = field(default_factory=list)
    row_dates: dict[int, str] = field(default_factory=dict)   # event index -> its own effective date

    def effective_date_of(self, i: int) -> str | None:
        return self.row_dates.get(i, self.effective_date)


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
    eff_dates, eff_at = [], []          # eff_at: (line number where the date ends, date)
    for m in EFFECTIVE.finditer(text):
        try:
            normal = re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", m.group(1)))
            d = datetime.strptime(normal, "%B %d, %Y").strftime("%Y-%m-%d")
        except ValueError:
            continue
        eff_dates.append(d)
        eff_at.append((text.count("\n", 0, m.end()), d))
    out = ParsedRelease(effective_date=eff_dates[0] if eff_dates else None)
    if len(set(eff_dates)) > 1:
        out.flags.append(f"several effective dates {sorted(set(eff_dates))}: check which applies to Nifty 500")
    if not eff_dates:
        out.flags.append("no effective date found")

    lines = text.splitlines()
    in_section, mode = False, None
    # Single-index notices (e.g. 2014-2015) have no section header: "...change in CNX 500
    # index ... The following company is being excluded:". Treat the whole text as the section.
    has_header = any(INDEX_HEADER.match(line) for line in lines)
    has_other_sections = any(ANY_SECTION.match(line) for line in lines)
    if not has_header and not has_other_sections and MENTION.search(text):
        in_section = True
    for n, line in enumerate(lines):
        # The latest effective date stated above a row applies to it: a release can move a
        # date ("... effective from March 16, 2017 ... instead of March 31, 2017") or give
        # each part its own ("A. Replacements effective March 24, 2015 ...").
        current = next((d for ln, d in reversed(eff_at) if ln <= n), None)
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
            if current and current != out.effective_date:
                out.row_dates[len(out.events) - 1] = current
            if m.group(3):
                d = datetime.strptime(re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", m.group(3))), "%B %d, %Y")
                out.row_dates[len(out.events) - 1] = d.strftime("%Y-%m-%d")
        elif mode and line.strip() and not FURNITURE.match(line):
            out.flags.append(f"unparsed line in Nifty 500 section: {line.strip()[:80]}")

    # One stock, a list of indices: "(Symbol: X) shall be excluded from the following indices:"
    for m in LISTED_INDICES.finditer(text):
        start = text.count("\n", 0, m.end())
        block = []
        for line in lines[start + 1:start + 60]:
            if re.match(r"^\s*\d+\s+\S", line) or re.match(r"^\s*sr\.?\s*no", line, re.I):
                block.append(line)
            elif block:
                break
        if any(INDEX_NAME_ROW.match(b) for b in block):
            action = "exclude" if m.group(2).lower() == "excluded" else "include"
            if (m.group(1), action) not in {(s_, a_) for s_, a_, _ in out.events}:
                out.events.append((m.group(1), action, "listed-indices notice"))
                current = next((d for ln, d in reversed(eff_at) if ln <= start), None)
                if current and current != out.effective_date:
                    out.row_dates[len(out.events) - 1] = current
    if out.events and len(out.row_dates) == len(out.events):
        out.flags = [f for f in out.flags if f != "no effective date found"]   # every row carries its own
    if MENTION.search(text) and not out.events:
        out.flags.append("mentions Nifty 500 but no events parsed (table layout, revocation or old format)")
    n_inc = sum(1 for _, a, _ in out.events if a == "include")
    n_exc = sum(1 for _, a, _ in out.events if a == "exclude")
    if n_inc != n_exc:
        out.flags.append(f"{n_inc} inclusions vs {n_exc} exclusions: an unbalanced change needs checking")
    return out
