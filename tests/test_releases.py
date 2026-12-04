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
