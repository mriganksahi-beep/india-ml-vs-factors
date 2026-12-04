"""Download small public NSE reference files into data/reference/ (committed).

* nifty500_constituents_<date>.csv  official current Nifty 500 list = the anchor
* symbol_changes.csv                 NSE's record of trading-symbol changes

The anchor file is saved under the date it was downloaded, because membership
is reconstructed backwards from that date.
"""
from __future__ import annotations

from datetime import date

from imvf.config import load_config, repo_path
from imvf.data.fetch import PoliteClient

SOURCES = {
    "nifty500": [
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    ],
    "symbol_changes": [
        "https://archives.nseindia.com/content/equities/symbolchange.csv",
        "https://nsearchives.nseindia.com/content/equities/symbolchange.csv",
    ],
}


def main() -> None:
    cfg = load_config()
    ref = repo_path(cfg["paths"]["reference"])
    ref.mkdir(parents=True, exist_ok=True)
    client = PoliteClient(pause_seconds=1.0)
    targets = {"nifty500": ref / f"nifty500_constituents_{date.today():%Y-%m-%d}.csv",
               "symbol_changes": ref / "symbol_changes.csv"}
    for name, urls in SOURCES.items():
        for url in urls:
            res = client.get(url)
            if res.status == "ok":
                targets[name].write_bytes(res.content)
                print(f"{name}: saved {targets[name].name} from {url}")
                break
            print(f"{name}: {url} -> {res.status} {res.detail}")
        else:
            raise SystemExit(f"could not download {name}; download it manually from NSE and save as {targets[name]}")


if __name__ == "__main__":
    main()
