"""Download NSE's daily "PR" archive for every trading day that has a bhavcopy.

Why: NSE's bhavcopy PREVCLOSE is NOT adjusted for splits and bonuses (verified on
Reliance 2017, Infosys 2018, TCS 2018 and IRCTC 2021, which all show -50% to -78%
"returns" on their ex-dates). The PR archive carries NSE's corporate-action list
(symbol, ex-date, purpose such as "BONUS 1:1"), which is used to adjust prices.

Only dates with a downloaded bhavcopy are fetched (trading days), so this is
quicker than the bhavcopy run. Resumable.

Output: data/raw/pr/YYYY/PRddmmyy.zip and data/raw/pr/fetch_log.csv
"""
from __future__ import annotations

import csv
from datetime import date

from imvf.config import load_config, repo_path
from imvf.data.fetch import PoliteClient

BASES = ["https://archives.nseindia.com/archives/equities/bhavcopy/pr",
         "https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr"]


def main() -> None:
    cfg = load_config()
    bhav_dir = repo_path(cfg["paths"]["raw_bhavcopy"])
    out_dir = bhav_dir.parent / "pr"
    out_dir.mkdir(parents=True, exist_ok=True)
    days = sorted(date(int(p.stem[:4]), int(p.stem[4:6]), int(p.stem[6:8])) for p in bhav_dir.glob("*/*.zip"))
    if not days:
        raise SystemExit("no bhavcopies found; the PR archive is fetched for bhavcopy dates only")

    log_path = out_dir / "fetch_log.csv"
    done = set()
    if log_path.exists():
        with open(log_path) as fh:
            done = {r["date"] for r in csv.DictReader(fh) if r["status"] in ("ok", "missing")}
    client = PoliteClient(pause_seconds=cfg["bhavcopy"]["request_pause_seconds"])
    counts = {"ok": 0, "missing": 0, "error": 0}
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["date", "status", "url", "detail"])
        for d in days:
            target = out_dir / str(d.year) / f"PR{d:%d%m%y}.zip"
            if d.isoformat() in done or target.exists():
                continue
            res = None
            for base in BASES:
                res = client.get(f"{base}/PR{d:%d%m%y}.zip")
                if res.status == "ok" and not res.content.startswith(b"PK"):
                    res.status, res.detail, res.content = "error", "HTTP 200 but not a zip", None
                if res.status == "ok":
                    break
            if res.status == "ok":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(res.content)
            counts[res.status] += 1
            w.writerow([d.isoformat(), res.status, res.url, res.detail])
            fh.flush()
            if sum(counts.values()) % 200 == 0:
                print(d, counts, flush=True)
    print("done:", counts, "- re-run to retry errors")


if __name__ == "__main__":
    main()
