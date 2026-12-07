# india-ml-vs-factors

**Question.** Does a machine-learning model find information in Indian stock prices and volumes that simple, well-known factors miss, and is that information large enough to trade after costs?

> Work in progress. This README will lead with the answer once the results exist.

## Data (public, official NSE sources only)

| Input | Source | Why |
|---|---|---|
| Daily prices, volumes | NSE equity bhavcopy (one file per trading day) | Lists every traded stock, including ones later delisted, merged or dropped from the index |
| Corporate-action adjustment | NSE's corporate-action list (Bc files in its daily PR archive), plus a short hand-checked file (`data/reference/corporate_actions_manual.csv`, every row with a public source) for events missing from that list | NSE's bhavcopy previous close is not adjusted for splits and bonuses, so ex-dates must be adjusted explicitly |
| Index membership over time | NSE Indices press releases (each event linked to its PDF), checked against 19 archived official Nifty 500 lists (99.86% match) | The universe on each date is the index as it was then, not as it is today |
| Symbol changes | NSE symbol-change file, plus renames detected from ISINs in the bhavcopy | One stable identity per company across renames |

Nothing derived from licensed or employer data is used or committed. Raw files are downloaded by scripts and never committed.

Full data note, checks and limitations: [docs/DATA.md](docs/DATA.md).

**Known limitation.** Returns are price returns: NSE's previous close is not adjusted for ordinary cash dividends. Special dividends large enough to look like a crash (Strides Arcolab's ₹500 in 2013, 57% of the price) are adjusted through the manual file.

## Running

```bash
pip install -r requirements.txt && pip install -e .
make test        # unit and point-in-time tests (no data needed)
make data        # downloads NSE files, builds the adjusted panel and the membership table
```

`notebooks/run_all.ipynb` runs the download steps in Google Colab (Runtime → Run all) and turns the raw files into small, resumable parquet chunks on Google Drive (`scripts/cache_raw.py`); `scripts/build_prices.py` reads those chunks when present, so the rest of the pipeline runs anywhere in minutes.
