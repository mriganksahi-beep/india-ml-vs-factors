"""Find NSE Indices press releases by trying every date, then parse all releases on disk.

Why: collect_index_releases.py finds releases through the Internet Archive's URL
index, which knows almost none before 2020. NSE Indices names its releases by
date (ind_prsDDMMYYYY.pdf, then ind_prsDDMMYYYY_1.pdf, _2, ... for more releases
on the same day), so asking for each weekday's file finds the ones the index missed.

Resumable: every name asked for is logged in probe_log.csv and not asked again.
If NSE Indices' own site does not answer, the archived copy of the same URL is
tried instead (slower).

Outputs (data/interim/releases/):
  pdf/                      downloaded releases (shared with collect_index_releases.py)
  probe_log.csv             name, status for every name tried
  release_index_all.csv     every release PDF on disk, with its announcement date
  candidate_events.csv      draft inclusions/exclusions from ALL releases on disk
  review_flags.csv          releases the parser could not fully read

Usage: python scripts/probe_index_releases.py [--start 2009-07-01] [--end 2021-12-31] [--parse-only]
"""
from __future__ import annotations

import argparse
import csv
import io
import time

import pandas as pd
import pdfplumber

from imvf.config import load_config, repo_path
from imvf.data.fetch import PoliteClient
from imvf.data.releases import announcement_date_from_url, parse_release_text

# www.niftyindices.com answers old releases with an HTML "Error 404" page and HTTP 200;
# the same files are still served at niftyindices.com without "www".
ROUTES = [
    ("niftyindices.com", "https://niftyindices.com/Press_Release/{name}"),
    ("www.niftyindices.com", "https://www.niftyindices.com/Press_Release/{name}"),
    ("archive", "https://web.archive.org/web/2016id_/https://niftyindices.com/Press_Release/{name}"),
]
LIVE = ROUTES[0][1]
KNOWN = ["ind_prs18092015.pdf", "ind_prs22042003.pdf"]   # releases known to exist (found by web search)
MAX_SUFFIX = 6                         # ind_prsDDMMYYYY_1 .. _6


def is_pdf(content: bytes | None) -> bool:
    """A real PDF, not an HTML error page served with HTTP 200."""
    return bool(content) and b"%PDF-" in content[:1024]


def choose_route(client: PoliteClient) -> str:
    for label, pattern in ROUTES:
        results = [client.get(pattern.format(name=k)) for k in KNOWN]
        good = sum(r.status == "ok" and is_pdf(r.content) for r in results)
        heads = [(r.content or b"")[:30] for r in results]
        print(f"route test {label}: {good}/{len(KNOWN)} known releases returned a PDF; first bytes {heads}",
              flush=True)
        if good == len(KNOWN):
            return pattern
    raise SystemExit("no route returned the known releases as PDFs")


def drop_fake_pdfs(pdf_dir) -> int:
    """Delete files saved earlier that are HTML error pages, so they are fetched again."""
    n = 0
    for path in pdf_dir.glob("*.pdf"):
        if not is_pdf(path.read_bytes()[:1024]):
            path.unlink()
            n += 1
    return n


def probe(start: str, end: str, pdf_dir, log_path) -> None:
    fake = drop_fake_pdfs(pdf_dir)
    print(f"removed {fake} saved files that were HTML error pages, not PDFs", flush=True)
    tried = set()
    if log_path.exists():
        tried = set(pd.read_csv(log_path)["name"])
    have = {p.name for p in pdf_dir.glob("*.pdf")}
    client = PoliteClient(pause_seconds=0.3)
    pattern = choose_route(client)
    days = pd.bdate_range(start, end)
    new_log = not log_path.exists()
    found = 0
    t0 = time.time()
    with open(log_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_log:
            w.writerow(["name", "status"])
        for i, d in enumerate(days):
            for k in range(MAX_SUFFIX + 1):
                name = f"ind_prs{d:%d%m%Y}{'' if k == 0 else f'_{k}'}.pdf"
                if name in have:
                    continue                     # already downloaded: look for the next suffix
                if name in tried:
                    if k > 0:
                        break                    # this suffix was missing last time too
                    continue
                res = client.get(pattern.format(name=name))
                ok = res.status == "ok" and is_pdf(res.content)
                if ok:
                    (pdf_dir / name).write_bytes(res.content)
                    found += 1
                status = "ok" if ok else (res.status if res.status != "ok" else "not a pdf")
                w.writerow([name, status])
                fh.flush()
                if not ok and k > 0:
                    break                        # no _k means no _k+1
                if not ok and k == 0:
                    # the base name missing does not rule out _1 (seen on NSE); try _1 once
                    continue
            if i % 100 == 0:
                print(f"{d:%Y-%m-%d}: {i}/{len(days)} days, {found} new releases, "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"probe done: {found} new releases", flush=True)


def pdf_text(raw: bytes) -> str:
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        return "\n".join(page.dedupe_chars().extract_text() or "" for page in pdf.pages)


def parse_all(pdf_dir, out) -> None:
    rows, events, flags = [], [], []
    for path in sorted(pdf_dir.glob("ind_prs*.pdf")):
        url = LIVE.format(name=path.name)
        announced = announcement_date_from_url(url)
        rows.append({"file": path.name, "announced": announced, "source_url": url})
        try:
            parsed = parse_release_text(pdf_text(path.read_bytes()))
        except Exception as exc:          # a corrupt PDF must be visible, not skipped
            flags.append({"file": path.name, "url": url, "flag": f"pdf read error: {exc}"})
            continue
        for i, (sym, action, company) in enumerate(parsed.events):
            events.append({"effective_date": parsed.effective_date_of(i), "symbol": sym, "action": action,
                           "announcement_date": announced, "source_url": url, "note": company})
        for f in parsed.flags:
            flags.append({"file": path.name, "url": url, "flag": f})
    idx = pd.DataFrame(rows).sort_values("announced")
    idx.to_csv(out / "release_index_all.csv", index=False)
    pd.DataFrame(events).to_csv(out / "candidate_events.csv", index=False)
    pd.DataFrame(flags, columns=["file", "url", "flag"]).to_csv(out / "review_flags.csv", index=False)
    ev = pd.DataFrame(events)
    print("releases on disk per year:")
    print(idx["announced"].str[:4].value_counts().sort_index().to_string())
    if not ev.empty:
        print("candidate events per year of effective date:")
        print(pd.to_datetime(ev["effective_date"], errors="coerce").dt.year.value_counts().sort_index().to_string())
    print(f"candidate events: {len(events)}; releases needing review: {len({f['file'] for f in flags})}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2009-07-01")
    ap.add_argument("--end", default="2021-12-31")
    ap.add_argument("--parse-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = repo_path(cfg["paths"]["interim"]) / "releases"
    pdf_dir = out / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    if not args.parse_only:
        probe(args.start, args.end, pdf_dir, out / "probe_log.csv")
    parse_all(pdf_dir, out)


if __name__ == "__main__":
    main()
