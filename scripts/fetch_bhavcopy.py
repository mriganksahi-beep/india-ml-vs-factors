"""Download one NSE equity bhavcopy per calendar day in the sample.

Every calendar day is tried (weekends included) because NSE occasionally holds
weekend sessions (Budget days, Diwali muhurat). Days with no file are recorded
as missing. The run is resumable: files already on disk are skipped.

Output: data/raw/bhavcopy/YYYY/YYYYMMDD.zip and data/raw/bhavcopy/fetch_log.csv

Usage:  python scripts/fetch_bhavcopy.py [--start 2010-01-01] [--end 2026-11-30]
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta

from imvf.config import load_config, repo_path
from imvf.data.bhavcopy import candidate_urls
from imvf.data.fetch import PoliteClient


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=cfg["sample"]["start"])
    ap.add_argument("--end", default=cfg["sample"]["end"])
    args = ap.parse_args()

    out_dir = repo_path(cfg["paths"]["raw_bhavcopy"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "fetch_log.csv"
    done = set()
    if log_path.exists():
        with open(log_path) as fh:
            done = {row["date"] for row in csv.DictReader(fh) if row["status"] in ("ok", "missing")}

    client = PoliteClient(pause_seconds=cfg["bhavcopy"]["request_pause_seconds"])
    d, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["date", "status", "url", "detail"])
        n_ok = n_missing = n_err = 0
        while d <= end:
            key = d.isoformat()
            target = out_dir / str(d.year) / f"{d:%Y%m%d}.zip"
            if key in done or target.exists():
                d += timedelta(days=1)
                continue
            result = None
            for url in candidate_urls(d):
                result = client.get(url)
                if result.status == "ok" and not result.content.startswith(b"PK"):
                    # NSE sometimes answers 200 with an HTML page; that is not a file.
                    result.status, result.detail, result.content = "error", "HTTP 200 but not a zip", None
                if result.status == "ok":
                    break
            if result.status == "ok":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(result.content)
                n_ok += 1
            elif result.status == "missing":
                n_missing += 1
            else:
                n_err += 1
            w.writerow([key, result.status, result.url, result.detail])
            fh.flush()
            if (n_ok + n_missing + n_err) % 100 == 0:
                print(f"{key}: ok={n_ok} missing={n_missing} errors={n_err}", flush=True)
            d += timedelta(days=1)
    print(f"done: ok={n_ok} missing={n_missing} errors={n_err}. Re-run to retry errors.")


if __name__ == "__main__":
    main()
