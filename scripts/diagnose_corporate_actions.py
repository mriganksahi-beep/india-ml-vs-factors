"""Print what is needed to fix the corporate-action parser. Reads files already downloaded.

* lines from NSE's Bc files that could not be read, by year, with examples
* the raw layout (header + 2 lines) of one Bc file per year
* every distinct wording of splits / face-value changes / consolidations and demergers
* all rows for a few named stocks (default IRCTC and VEDL)

Usage: python scripts/diagnose_corporate_actions.py [SYMBOL ...]
"""
from __future__ import annotations

import sys
import zipfile

import pandas as pd

from imvf.config import load_config, repo_path
from imvf.data.corporate_actions import read_bc_files


def main() -> None:
    cfg = load_config()
    symbols = sys.argv[1:] or ["IRCTC", "VEDL"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 160)
    pr = repo_path(cfg["paths"]["raw_bhavcopy"]).parent / "pr"

    print("RAW LAYOUT by year (header + 2 lines of one Bc file):")
    for ydir in sorted(pr.glob("20*")):
        zips = sorted(ydir.glob("PR*.zip"))
        if not zips:
            continue
        z = zips[len(zips) // 2]
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.lower().startswith("bc")]
            if names:
                print(f"\n{z.name}/{names[0]}")
                print("\n".join(zf.read(names[0]).decode("latin-1").splitlines()[:3]))

    bc, unaligned = read_bc_files(pr)
    unaligned["year"] = "20" + unaligned["source"].str[6:8]
    print(f"\nUNREADABLE LINES: {len(unaligned)} by year:")
    print(unaligned["year"].value_counts().sort_index().to_string())
    for year, g in unaligned.groupby("year"):
        print(f"\n--- {year}: {len(g)} lines, examples:")
        print("\n".join(g["line"].drop_duplicates().head(3)))

    p = bc["purpose"].str.upper()
    print("\nPURPOSES mentioning split / face value / consolidation (top 60):")
    split_like = bc[p.str.contains(r"SPLIT|SPLT|SUB-DIV|SUBDIV|SUB DIV|FACE VALUE|F\.V|FV |CONSOL", regex=True)]
    print(split_like["purpose"].str.strip().value_counts().head(60).to_string())
    print("\nPURPOSES mentioning demerger / arrangement / scheme (top 30):")
    dem_like = bc[p.str.contains(r"DEMERG|DE-MERG|DE MERG|ARRANGEMENT|SCHEME", regex=True)]
    print(dem_like["purpose"].str.strip().value_counts().head(30).to_string())

    for sym in symbols:
        print(f"\nALL {sym} rows (readable):")
        print(bc[bc["symbol"] == sym].drop_duplicates(["ex_date", "purpose"]).to_string())
        hits = unaligned[unaligned["line"].str.contains(f",{sym},", regex=False)]["line"].drop_duplicates()
        print(f"{sym} in unreadable lines ({len(hits)}):")
        print("\n".join(hits.head(10)))


if __name__ == "__main__":
    main()
