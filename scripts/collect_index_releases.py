"""Collect NSE Indices press releases and official Nifty 500 lists, then draft the events file.

Step 1  List press-release PDFs (ind_prsDDMMYYYY*.pdf) known to the Internet
        Archive's URL index for NSE's hosts. The archive is used only to
        *find* URLs; each PDF is downloaded from NSE where it still exists, and
        from the archived copy of the same NSE URL otherwise.
Step 2  Extract Nifty 500 inclusions/exclusions with imvf.data.releases.
Step 3  Collect archived copies of NSE's official ind_nifty500list.csv. These
        dated official lists are a public check on the reconstruction.

Outputs (data/interim/releases/):
  release_index.csv        every release found, with year counts printed so gaps are visible
  candidate_events.csv     draft events: review each row against its PDF, then save the
                           reviewed rows as data/reference/nifty500_events.csv
  review_flags.csv         releases the parser could not fully read
  official_lists.csv       (snapshot_date, symbol, source_url) from archived official lists
"""
from __future__ import annotations

import io
import json
import re

import pandas as pd
import pdfplumber

from imvf.config import load_config, repo_path
from imvf.data.fetch import PoliteClient
from imvf.data.releases import announcement_date_from_url, parse_release_text

CDX = "https://web.archive.org/cdx/search/cdx"
RELEASE_PREFIXES = [
    "niftyindices.com/Press_Release/",
    "www.niftyindices.com/Press_Release/",
    "nsearchives.nseindia.com/web/sites/default/files/",
    "nsearchives.nseindia.com/web/pressrelease/",
    "www.nseindia.com/content/press/",
    "www1.nseindia.com/content/press/",
]
LIST_URLS = [
    "archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "www1.nseindia.com/content/indices/ind_nifty500list.csv",
    "www.nseindia.com/content/indices/ind_nifty500list.csv",
    "niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "www.nseindia.com/content/indices/ind_cnx500list.csv",
]


def cdx_query(client: PoliteClient, url: str, prefix: bool) -> list[dict]:
    params = f"?url={url}&output=json&fl=original,timestamp,statuscode,digest&filter=statuscode:200"
    params += "&matchType=prefix&collapse=urlkey" if prefix else "&collapse=digest"
    res = client.get(CDX + params)
    if res.status != "ok":
        print(f"  CDX {url}: {res.status} {res.detail}")
        return []
    rows = json.loads(res.content)
    return [dict(zip(rows[0], r)) for r in rows[1:]] if rows else []


def pdf_text(raw: bytes) -> str:
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        return "\n".join(page.dedupe_chars().extract_text() or "" for page in pdf.pages)


def fetch_live_or_archived(client: PoliteClient, original: str, timestamp: str) -> tuple[bytes | None, str]:
    live = original if original.startswith("http") else "https://" + original
    res = client.get(live.replace("http://", "https://"))
    if res.status == "ok":
        return res.content, "nse"
    res = client.get(f"https://web.archive.org/web/{timestamp}id_/{original}")
    return (res.content, "archive_copy") if res.status == "ok" else (None, res.detail)


def main() -> None:
    cfg = load_config()
    out = repo_path(cfg["paths"]["interim"]) / "releases"
    pdf_dir = out / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    client = PoliteClient(pause_seconds=1.0)

    # Step 1: find release URLs
    found = []
    for pfx in RELEASE_PREFIXES:
        rows = cdx_query(client, pfx, prefix=True)
        found += [r for r in rows if re.search(r"ind_prs\d{8}", r["original"], re.I)
                  and r["original"].lower().endswith(".pdf")]
        print(f"{pfx}: {len(rows)} archived URLs")
    idx = pd.DataFrame(found)
    if idx.empty:
        raise SystemExit("no releases found; check network access to web.archive.org")
    idx["file"] = idx["original"].str.extract(r"(ind_prs[^/?]*\.pdf)", flags=re.I)[0].str.lower()
    idx["announced"] = idx["original"].map(announcement_date_from_url)
    idx = idx.dropna(subset=["announced"]).drop_duplicates("file").sort_values("announced")
    idx.to_csv(out / "release_index.csv", index=False)
    print("releases per year (look for gaps):")
    print(idx["announced"].str[:4].value_counts().sort_index().to_string())

    # Step 2: download and parse
    events, flags = [], []
    for r in idx.itertuples(index=False):
        path = pdf_dir / r.file
        if not path.exists():
            raw, how = fetch_live_or_archived(client, r.original, r.timestamp)
            if raw is None:
                flags.append({"file": r.file, "url": r.original, "flag": f"download failed: {how}"})
                continue
            path.write_bytes(raw)
        try:
            parsed = parse_release_text(pdf_text(path.read_bytes()))
        except Exception as exc:  # a corrupt PDF must be visible, not skipped
            flags.append({"file": r.file, "url": r.original, "flag": f"pdf read error: {exc}"})
            continue
        for sym, action, company in parsed.events:
            events.append({"effective_date": parsed.effective_date, "symbol": sym, "action": action,
                           "announcement_date": r.announced, "source_url": r.original,
                           "note": company})
        for f in parsed.flags:
            flags.append({"file": r.file, "url": r.original, "flag": f})
    pd.DataFrame(events).to_csv(out / "candidate_events.csv", index=False)
    pd.DataFrame(flags).to_csv(out / "review_flags.csv", index=False)
    print(f"candidate events: {len(events)}; releases needing review: {len({f['file'] for f in flags})}")

    # Step 3: archived official constituent lists
    lists = []
    for url in LIST_URLS:
        for snap in cdx_query(client, url, prefix=False):
            res = client.get(f"https://web.archive.org/web/{snap['timestamp']}id_/{snap['original']}")
            if res.status != "ok":
                continue
            try:
                df = pd.read_csv(io.BytesIO(res.content))
            except Exception:
                continue
            sym_col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
            if sym_col is None:
                continue
            for s in df[sym_col].dropna():
                lists.append({"snapshot_date": pd.Timestamp(snap["timestamp"][:8]).date().isoformat(),
                              "symbol": str(s).strip().upper(), "source_url": snap["original"]})
    snaps = pd.DataFrame(lists).drop_duplicates(["snapshot_date", "symbol"])
    snaps.to_csv(out / "official_lists.csv", index=False)
    if not snaps.empty:
        print(f"official list snapshots: {snaps['snapshot_date'].nunique()} dates, "
              f"{snaps['snapshot_date'].min()} .. {snaps['snapshot_date'].max()}")


if __name__ == "__main__":
    main()
