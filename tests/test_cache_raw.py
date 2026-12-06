"""The raw cache must hold exactly what parsing the raw files gives, and resume safely."""
import importlib.util
import io
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _zip_bytes(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def _bhav(day: str, close: float) -> str:   # day like 03-JAN-2012
    return ("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,\n"
            f"AAA,EQ,10,11,9,{close},{close},10,1000,10500,{day},50,INE000A01011,\n"
            f"BBB,BE,20,21,19,20,20,20.5,500,10000,{day},10,INE000B01011,\n")


BC = ("SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
      "EQ,AAA,AAA LTD,10/07/2012,,,09/07/2012,,,BONUS 1:1\n")


def _setup(tmp_path, monkeypatch):
    root = tmp_path / "data"
    days = [("03-JAN-2012", "20120103.zip", 10.5), ("09-JUL-2012", "20120709.zip", 5.4)]   # names as fetch_bhavcopy.py saves them
    for day, fname, close in days:
        d = root / "raw" / "bhavcopy" / "2012"
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_bytes(_zip_bytes("cm.csv", _bhav(day, close)))
    for name in ["PR020712.zip", "PR030712.zip"]:       # the same Bc row listed on two days
        d = root / "raw" / "pr" / "2012"
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_bytes(_zip_bytes("Bc020712.csv", BC))
    monkeypatch.setenv("IMVF_DATA_ROOT", str(root))
    return root


def test_cache_matches_raw_and_resumes(tmp_path, monkeypatch):
    root = _setup(tmp_path, monkeypatch)
    cache_raw, build = _load("cache_raw"), _load("build_prices")
    cache_raw.main()
    cache = root / "interim" / "raw_cache"
    assert sorted(p.name for p in cache.glob("*.parquet")) == ["bc_2012.parquet", "bhav_2012H1.parquet",
                                                              "bhav_2012H2.parquet"]
    panel, bc, unaligned = build.load_raw_cache(cache)
    direct = build.parse_raw_files(root / "raw" / "bhavcopy", root / "interim", ["EQ", "BE", "BZ"])
    pd.testing.assert_frame_equal(panel.sort_values(["date", "symbol"]).reset_index(drop=True),
                                  direct[panel.columns].sort_values(["date", "symbol"]).reset_index(drop=True))
    assert bc[["symbol", "purpose", "source"]].values.tolist() == [["AAA", "BONUS 1:1", "PR020712.zip"]]
    assert bc["ex_date"].tolist() == [pd.Timestamp("2012-07-09")] and unaligned.empty

    # A re-run with nothing new rewrites nothing.
    stamps = {p.name: p.stat().st_mtime_ns for p in cache.glob("*.parquet")}
    cache_raw.main()
    assert {p.name: p.stat().st_mtime_ns for p in cache.glob("*.parquet")} == stamps

    # A new download is picked up: only its chunk is rebuilt.
    d = root / "raw" / "bhavcopy" / "2012"
    (d / "20120710.zip").write_bytes(_zip_bytes("x.csv", _bhav("10-JUL-2012", 5.5)))
    cache_raw.main()
    after = {p.name: p.stat().st_mtime_ns for p in cache.glob("*.parquet")}
    assert after["bhav_2012H1.parquet"] == stamps["bhav_2012H1.parquet"]
    assert after["bhav_2012H2.parquet"] != stamps["bhav_2012H2.parquet"]
    assert build.load_raw_cache(cache)[0]["date"].nunique() == 3


def test_incomplete_cache_stops(tmp_path, monkeypatch):
    root = _setup(tmp_path, monkeypatch)
    cache_raw, build = _load("cache_raw"), _load("build_prices")
    cache_raw.main()
    cache = root / "interim" / "raw_cache"
    (cache / "bhav_2012H2.parquet").unlink()
    try:
        build.load_raw_cache(cache)
    except SystemExit as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("an incomplete cache must stop the build")
