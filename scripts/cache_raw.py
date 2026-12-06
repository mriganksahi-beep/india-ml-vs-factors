"""Turn the raw NSE downloads into small, resumable parquet chunks.

Parsing ~8,400 zip files straight off Google Drive takes longer than a free
Colab session lasts. This step parses them once, half a year at a time, and
writes each chunk atomically, so a disconnect loses at most the chunk in
progress and a re-run continues where it stopped.

Outputs (data/interim/raw_cache/):
  bhav_YYYYH1.parquet / bhav_YYYYH2.parquet   parsed bhavcopy rows (series EQ/BE/BZ),
                                              one row per symbol-day
  bc_YYYY.parquet                             corporate-action rows from the PR archive,
                                              duplicates across daily files collapsed
                                              (first file that listed a row is kept)
  bc_unaligned_YYYY.csv                       Bc lines whose fields could not be located
  manifest.csv                                one line per chunk: files parsed, rows

Each chunk stays under ~10 MB so it can also be read through a Drive connector.
A chunk is rebuilt only when the number of raw files behind it changes, so new
downloads are picked up and finished chunks are never parsed twice.
"""
from __future__ import annotations

import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

from imvf.config import load_config, repo_path
from imvf.data.bhavcopy import one_row_per_symbol, parse_bhavcopy
from imvf.data.corporate_actions import parse_nse_date, read_bc_csv

BHAV_COLUMNS = ["date", "symbol", "series", "isin", "open", "high", "low", "close", "prev_close",
                "volume", "turnover_inr", "trades"]


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def _date_of_bhav(path: Path) -> pd.Timestamp:
    """Session date from either NSE file name (cm01JAN2010bhav.csv.zip or BhavCopy_..._YYYYMMDD_...)."""
    name = path.name
    if name.lower().startswith("cm"):
        return pd.to_datetime(name[2:11], format="%d%b%Y")
    digits = [p for p in name.split("_") if p.isdigit() and len(p) == 8]
    return pd.to_datetime(digits[0], format="%Y%m%d")


def _date_of_pr(path: Path) -> pd.Timestamp:
    return pd.to_datetime(path.stem[2:8], format="%d%m%y")      # PRddmmyy.zip


def load_manifest(cache: Path) -> dict[str, int]:
    f = cache / "manifest.csv"
    if not f.exists():
        return {}
    m = pd.read_csv(f)
    return dict(zip(m["chunk"], m["n_files"]))


def save_manifest(cache: Path, rows: dict[str, tuple[int, int]]) -> None:
    m = pd.DataFrame([(k, n, r) for k, (n, r) in sorted(rows.items())], columns=["chunk", "n_files", "rows"])
    m.to_csv(cache / "manifest.csv", index=False)


def main() -> None:
    cfg = load_config()
    raw_dir = repo_path(cfg["paths"]["raw_bhavcopy"])
    pr_dir = raw_dir.parent / "pr"
    cache = repo_path(cfg["paths"]["interim"]) / "raw_cache"
    cache.mkdir(parents=True, exist_ok=True)
    series = cfg["bhavcopy"]["series"]

    done = load_manifest(cache)
    rows: dict[str, tuple[int, int]] = {}
    if (cache / "manifest.csv").exists():
        m = pd.read_csv(cache / "manifest.csv")
        rows = {k: (n, r) for k, n, r in m[["chunk", "n_files", "rows"]].itertuples(index=False)}

    # Bhavcopy, by half-year
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in sorted(raw_dir.glob("*/*.zip")):
        d = _date_of_bhav(f)
        groups[f"bhav_{d.year}H{1 if d.month <= 6 else 2}"].append(f)
    failures = []
    for chunk, files in sorted(groups.items()):
        if done.get(chunk) == len(files) and (cache / f"{chunk}.parquet").exists():
            continue
        frames, bad = [], []
        for f in files:
            try:
                frames.append(parse_bhavcopy(f.read_bytes(), series))
            except Exception as exc:
                bad.append((f.name, str(exc)[:200]))
        if bad:                       # never cache a chunk with a hole in it
            failures += bad
            print(f"{chunk}: {len(bad)} files failed to parse, chunk not written", flush=True)
            continue
        df = one_row_per_symbol(pd.concat(frames, ignore_index=True), series)[BHAV_COLUMNS]
        _write_atomic(df, cache / f"{chunk}.parquet")
        rows[chunk] = (len(files), len(df))
        save_manifest(cache, rows)
        print(f"{chunk}: {len(files)} sessions, {len(df):,} rows", flush=True)

    # Corporate-action lists, by year
    pr_groups: dict[str, list[Path]] = defaultdict(list)
    for z in sorted(pr_dir.glob("*/PR*.zip")):
        pr_groups[f"bc_{_date_of_pr(z).year}"].append(z)
    for chunk, zips in sorted(pr_groups.items()):
        if done.get(chunk) == len(zips) and (cache / f"{chunk}.parquet").exists():
            continue
        frames, unaligned = [], []
        for z in zips:
            try:
                with zipfile.ZipFile(z) as zf:
                    names = [n for n in zf.namelist() if n.lower().startswith("bc") and n.lower().endswith(".csv")]
                    for n in names:
                        raw = zf.read(n)
                        if not raw.strip():
                            continue
                        df, bad = read_bc_csv(raw)
                        unaligned += [{"source": z.name, "line": b} for b in bad]
                        frames.append(pd.DataFrame({"symbol": df["SYMBOL"].str.strip().str.upper(),
                                                    "ex_date_text": df["EX_DT"].str.strip(),
                                                    "purpose": df["PURPOSE"].str.strip(),
                                                    "source": z.name}))
            except (zipfile.BadZipFile, ValueError) as exc:
                failures.append((z.name, str(exc)[:200]))
        if not frames:
            continue
        bc = pd.concat(frames, ignore_index=True)
        n_raw = len(bc)
        # The same row is repeated in every daily file until its ex-date passes; keep the first.
        bc["_order"] = pd.to_datetime(bc["source"].str[2:8], format="%d%m%y")
        bc = (bc.sort_values("_order").drop_duplicates(["symbol", "ex_date_text", "purpose"])
              .drop(columns="_order").reset_index(drop=True))
        _write_atomic(bc, cache / f"{chunk}.parquet")
        pd.DataFrame(unaligned, columns=["source", "line"]).to_csv(cache / f"bc_unaligned_{chunk[3:]}.csv", index=False)
        rows[chunk] = (len(zips), len(bc))
        save_manifest(cache, rows)
        print(f"{chunk}: {len(zips)} files, {n_raw:,} rows -> {len(bc):,} distinct, "
              f"{len(unaligned)} unreadable lines", flush=True)

    total = pd.DataFrame([(k, n, r) for k, (n, r) in sorted(rows.items())], columns=["chunk", "n_files", "rows"])
    print(total.to_string(index=False))
    if failures:
        pd.DataFrame(failures, columns=["file", "error"]).to_csv(cache / "cache_failures.csv", index=False)
        sys.exit(f"{len(failures)} raw files failed; see raw_cache/cache_failures.csv. Finished chunks are kept.")


if __name__ == "__main__":
    main()
