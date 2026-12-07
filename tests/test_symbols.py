import pandas as pd

from imvf.data.symbols import SymbolResolver, load_symbol_changes


def _changes() -> pd.DataFrame:
    return pd.DataFrame({
        "old": ["AAA", "BBB", "OLDCO"],
        "new": ["BBB", "CCC", "NEWCO"],
        "change_date": pd.to_datetime(["2015-06-01", "2020-01-01", "2018-01-01"]),
    })


def test_chain_of_renames_resolves_to_latest():
    r = SymbolResolver(_changes())
    assert r.resolve("AAA", "2014-01-01") == "CCC"
    assert r.resolve("BBB", "2016-01-01") == "CCC"
    assert r.resolve("CCC", "2021-01-01") == "CCC"


def test_symbol_reused_after_rename_is_a_different_stock():
    # AAA was renamed in 2015; a row under "AAA" in 2017 is some other company.
    r = SymbolResolver(_changes())
    assert r.resolve("AAA", "2017-03-01") == "AAA"


def test_rename_date_boundary():
    r = SymbolResolver(_changes())
    assert r.resolve("BBB", "2020-01-01") == "CCC"   # old symbol seen on the change date: same company
    assert r.resolve("BBB", "2020-01-02") == "BBB"   # seen after the change: the symbol was reused


def test_resolve_frame_matches_scalar():
    r = SymbolResolver(_changes())
    df = pd.DataFrame({"symbol": ["AAA", "AAA", "ZZZ"],
                       "date": pd.to_datetime(["2014-01-01", "2017-01-01", "2014-01-01"])})
    assert r.resolve_frame(df).tolist() == ["CCC", "AAA", "ZZZ"]


def test_load_symbol_changes_with_and_without_header(tmp_path):
    body = "Alpha Ltd,AAA,BBB,01-JUN-2015\nBeta Ltd,BBB,CCC,01-JAN-2020\n"
    with_header = tmp_path / "h.csv"
    with_header.write_text("SM_NAME,SM_KEY_SYMBOL,SM_NEW_SYMBOL,SM_APPLICABLE_FROM\n" + body)
    no_header = tmp_path / "n.csv"
    no_header.write_text(body)
    for p in (with_header, no_header):
        ch = load_symbol_changes(str(p))
        assert ch["old"].tolist() == ["AAA", "BBB"]
        assert ch["change_date"].tolist() == list(pd.to_datetime(["2015-06-01", "2020-01-01"]))


def test_self_maps_and_same_day_reversals_do_not_loop(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("Q Ltd,QUALITY,QUALITY,01-JAN-2018\nX Ltd,AAA,BBB,01-JAN-2019\nX Ltd,BBB,AAA,01-JAN-2019\n")
    ch = load_symbol_changes(str(f))
    assert "QUALITY" not in ch["old"].tolist()             # self-map dropped
    r = SymbolResolver(ch)
    assert r.resolve("QUALITY", "2017-01-01") == "QUALITY"
    assert r.resolve("AAA", "2018-06-01") == "BBB"         # same-day reversal is not followed back


def test_isin_renames_found_and_combined():
    from imvf.data.symbols import combine_symbol_changes, isin_symbol_changes
    d = pd.to_datetime
    panel = pd.DataFrame({
        "date": d(["2022-01-11", "2022-01-12", "2022-01-13", "2022-01-14", "2022-01-12", "2022-01-13"]),
        "symbol": ["PHILIPCARB", "PHILIPCARB", "PCBL", "PCBL", "AAA", "BBB"],
        "isin": ["INE602A01023"] * 4 + ["INE1", "INE2"]})
    found = isin_symbol_changes(panel)
    assert found[["old", "new"]].values.tolist() == [["PHILIPCARB", "PCBL"]]
    assert found["change_date"].iloc[0] == pd.Timestamp("2022-01-13")
    nse = pd.DataFrame({"old": ["X"], "new": ["Y"], "change_date": d(["2020-01-01"])})
    both = combine_symbol_changes(nse, found)
    r = SymbolResolver(both)
    assert r.resolve("PHILIPCARB", "2021-06-01") == "PCBL" and r.resolve("X", "2019-01-01") == "Y"
    # already in NSE's file: not added twice
    assert len(combine_symbol_changes(both, found)) == 2


def test_rename_with_new_isin_of_same_issuer():
    from imvf.data.symbols import isin_symbol_changes
    d = pd.to_datetime
    panel = pd.DataFrame({
        "date": d(["2014-02-25", "2014-02-26", "2014-03-14", "2014-03-17", "2014-03-14"]),
        "symbol": ["CASTROL", "CASTROL", "CASTROLIND", "CASTROLIND", "OTHER"],
        "isin": ["INE172A01019", "INE172A01019", "INE172A01027", "INE172A01027", "INE999Z01011"]})
    found = isin_symbol_changes(panel)
    assert found[["old", "new", "how"]].values.tolist() == [["CASTROL", "CASTROLIND", "same issuer, new ISIN"]]
