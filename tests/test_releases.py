from imvf.data.releases import announcement_date_from_url, parse_release_text

STANDARD = """PRESS RELEASE
Mumbai, August 17, 2023
These changes shall become effective from September 29, 2023 (close of September 28, 2023).
1) Replacements on account of semi-annual review of broad market indices:
a) Nifty 50
The following companies are being excluded:
Sr. No. Company Name Symbol
1 Bharat Petroleum Corporation Ltd. BPCL
b) Nifty 500
The following companies are being excluded:
Sr. No. Company Name Symbol
1 Archean Chemical Industries Ltd. ACI
2 Bajaj & Co Ltd. M&MFIN
The following companies are being included:
Sr. No. Company Name Symbol
1 Siemens Ltd.* SIEMENS
2 Bharti Hexacom Ltd. BHARTIHEXA
c) Nifty Midcap 150
The following companies are being excluded:
1 Some Midcap Ltd. SOMEMID
"""


def test_standard_release():
    r = parse_release_text(STANDARD)
    assert r.effective_date == "2023-09-29"
    assert ("ACI", "exclude", "Archean Chemical Industries Ltd.") in r.events
    assert ("M&MFIN", "exclude", "Bajaj & Co Ltd.") in r.events
    assert ("SIEMENS", "include", "Siemens Ltd.*") in r.events or ("SIEMENS", "include", "Siemens Ltd.") in r.events
    syms = {s for s, _, _ in r.events}
    assert "BPCL" not in syms and "SOMEMID" not in syms     # other indices are ignored
    assert r.flags == []


def test_unbalanced_and_table_formats_are_flagged():
    table = ("effective from March 28, 2024\n"
             "Index Name Security Name Symbol Remarks\n1 Nifty 500 Indian Renewable Energy Dev. IREDA Inclusion revoked\n")
    r = parse_release_text(table)
    assert any("no events parsed" in f for f in r.flags)


def test_variant_indices_do_not_count_as_nifty500():
    text = "effective from June 28, 2024\n5) Nifty500 Ahimsa\nThe following companies are being excluded:\n1 3M India Ltd. 3MINDIA\n"
    r = parse_release_text(text)
    assert r.events == [] and not any("no events parsed" in f for f in r.flags)


def test_announcement_date_from_filename():
    assert announcement_date_from_url("https://niftyindices.com/Press_Release/ind_prs17082023.pdf") == "2023-08-17"
    assert announcement_date_from_url("https://x/ind_prs15092025_1.pdf") == "2025-09-15"
    assert announcement_date_from_url("https://x/other.pdf") is None


OLD_PER_ROW_DATES = """PRESS RELEASE
The Index Maintenance Sub-Committee has decided to make the following changes in
various indices in this regard as per the effective dates given below:
1) S&P CNX 500 Index
The following companies are being excluded:
Sr. No. Company Name Symbol Effective Date
1 Zuari Industries Limited ZUARIAGRO April 9, 2012
2 Alfa Laval (India) Limited ALFALAVAL April 12, 2012
The following companies are being included:
Sr. No. Company Name Symbol Effective Date
1 United Breweries (Holdings) Limited UBHOLDINGS April 9, 2012
2 J. Kumar Infraprojects Limited JKIL April 12, 2012
2) CNX Smallcap Index
The following company is being excluded:
Sr. No. Company Name Symbol Effective Date
1 Zuari Industries Limited ZUARIAGRO April 9, 2012
Place: Mumbai
Date: April 4, 2012
"""

SINGLE_INDEX_NO_HEADER = """PRESS RELEASE
The Index Maintenance Sub-Committee has decided to make the following change in
CNX 500 index to be effective from June 30, 2014 on account of proposed scheme of
arrangement in Mahindra Ugine Steel Company Ltd.
The following company is being excluded:
Sr. No. Company Name Symbol
1 Mahindra Ugine Steel Company Ltd. MAHINDUGIN
The following company is being included:
Sr. No. Company Name Symbol
1 Rain Industries Ltd. RAIN
Place: Mumbai
Date: June 18, 2014
"""

SPLIT_TABLE_HEADER = """These changes shall become effective from March 16, 2017 (close of March 15, 2017).
(1) NIFTY 500 Index:
The following companies are being excluded:
Sr.
Company Name Symbol
No.
1 State Bank of Mysore MYSOREBANK
The following companies are being included:
Sr.
Company Name Symbol
No.
1 Mahanagar Gas Ltd. MGL
2) NIFTY Smallcap 250
The following companies are being excluded:
1 State Bank of Mysore MYSOREBANK
"""


def test_old_release_with_per_row_dates():
    r = parse_release_text(OLD_PER_ROW_DATES)
    assert [(s, a, r.effective_date_of(i)) for i, (s, a, _) in enumerate(r.events)] == [
        ("ZUARIAGRO", "exclude", "2012-04-09"), ("ALFALAVAL", "exclude", "2012-04-12"),
        ("UBHOLDINGS", "include", "2012-04-09"), ("JKIL", "include", "2012-04-12")]
    assert r.flags == []


def test_single_index_notice_without_section_header():
    r = parse_release_text(SINGLE_INDEX_NO_HEADER)
    assert r.effective_date == "2014-06-30"
    assert [(s, a) for s, a, _ in r.events] == [("MAHINDUGIN", "exclude"), ("RAIN", "include")]
    assert r.flags == []


def test_bracketed_header_and_split_table_header():
    r = parse_release_text(SPLIT_TABLE_HEADER)
    assert [(s, a) for s, a, _ in r.events] == [("MYSOREBANK", "exclude"), ("MGL", "include")]
    assert r.flags == []


RESCHEDULED = """On February 16, 2017 IISL had announced replacements that shall become effective from March 31, 2017.
In view of the above, the date has been rescheduled and shall become effective from March 16, 2017 (close
of March 15, 2017) instead of March 31, 2017.
1) NIFTY 500 Index
The following companies are being excluded:
1 State Bank of Mysore MYSOREBANK
The following companies are being included:
1 Mahanagar Gas Ltd. MGL
"""

TWO_PARTS = """A. Replacements effective March 24, 2015 (close of March 23, 2015):
1) CNX 500 Index
The following company is being excluded:
1 Alpha Ltd. ALPHA
The following company is being included:
1 Beta Ltd. BETA
B. Replacements effective March 27, 2015 (close of March 26, 2015):
1) CNX 500 Index
The following company is being excluded:
1 Gamma Ltd. GAMMA
The following company is being included:
1 Delta Ltd. DELTA
"""


def test_latest_date_above_a_row_applies():
    r = parse_release_text(RESCHEDULED)
    assert {s: r.effective_date_of(i) for i, (s, _, _) in enumerate(r.events)} == {
        "MYSOREBANK": "2017-03-16", "MGL": "2017-03-16"}
    r = parse_release_text(TWO_PARTS)
    assert {s: r.effective_date_of(i) for i, (s, _, _) in enumerate(r.events)} == {
        "ALPHA": "2015-03-24", "BETA": "2015-03-24", "GAMMA": "2015-03-27", "DELTA": "2015-03-27"}


DOT_NUMBERED = """These changes shall be effective from November 28, 2014 (close of November 27, 2014).
4. CNX 500 index:
The following company is being excluded:
Sr. No. Company Name Symbol
1 Ranbaxy Laboratories Ltd. RANBAXY
The following company is being included:
Sr. No. Company Name Symbol
1 Tilaknagar Industries Ltd. TI
5. CNX Midcap index:
The following company is being included:
Sr. No. Company Name Symbol
1 Jaiprakash Associates Ltd. JPASSOCIAT
"""


def test_dot_numbered_sections_end_the_nifty_500_section():
    r = parse_release_text(DOT_NUMBERED)
    assert [(s, a) for s, a, _ in r.events] == [("RANBAXY", "exclude"), ("TI", "include")]


LISTED = """These changes shall become effective from August 30, 2024 (close of August 29, 2024).
A. Exclusion of Tata Motors Ltd. 'A' Ordinary Shares - DVR:
On account of ... Tata Motors Ltd., 'A' Ordinary Shares -
DVR (Symbol: TATAMTRDVR) shall be excluded from the following indices:
Sr. No. Index Name
1 Nifty 100
2 Nifty 500
3 Nifty500 Equal Weight
Consequently, the equity shares of Tata Motors Ltd. shall be revised.
"""


def test_one_stock_listed_indices_notice():
    r = parse_release_text(LISTED)
    assert [(s, a, r.effective_date_of(i)) for i, (s, a, _) in enumerate(r.events)] == [
        ("TATAMTRDVR", "exclude", "2024-08-30")]
    r2 = parse_release_text(LISTED.replace("2 Nifty 500\n", ""))
    assert r2.events == []          # only Nifty 500 matters, not Nifty500 Equal Weight
