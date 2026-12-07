# Data note: NSE prices and Nifty 500 membership, 2010–2026

Built only from public, official NSE sources by the scripts in this repo. Raw files are
downloaded, not committed. The small reference files that define the universe are
committed under `data/reference/`.

## What it contains

| | |
|---|---|
| Prices | Every NSE equity (series EQ, BE, BZ), 4 Jan 2010 – 30 Nov 2026: 4,197 sessions, 7.39 million stock-days, 3,857 companies (4,455 traded symbols) |
| Fields | open, high, low, close, previous close, volume, traded value, number of trades (missing 2010 – mid 2011), ISIN, adjusted close, daily adjusted return |
| Universe | Point-in-time Nifty 500 (CNX 500 before 2015) membership for every day: 1,750 dated changes, 1,083 distinct members (`nifty500_events.csv`, `nifty500_membership.csv`) |

## Sources

- **Daily bhavcopy** (legacy and UDiFF formats): prices, volumes, ISIN.
- **NSE corporate-action lists** (`Bc` files in the daily PR archive): splits, bonuses, demergers.
- **NSE symbol-change file**, plus renames detected from ISINs in the bhavcopy. That adds 65 renames NSE's file lacks, e.g. PHILIPCARB → PCBL, and CASTROL → CASTROLIND across a face-value change.
- **NSE Indices press releases**: 1,376 releases (2009–2026), fetched by date from `niftyindices.com`.
- **Official Nifty 500 constituent lists**: today's file, plus 19 archived copies (2014–2026) used as checkpoints.

## How prices are adjusted

NSE's previous close is **not** adjusted for splits or bonuses. Returns are therefore adjusted
explicitly, on the first trading day on or after each ex-date:

- **Splits and bonuses:** 1,167 factors from NSE's lists. A factor is applied only when it brings that day's move closer to zero.
- **Unclear wording:** 5 factors are chosen from prices where NSE's text is cut off or contradictory, and only when exactly one standard factor fits.
- **Demergers:** 118 ex-dates are neutralised.
- **Base-price resets:** 115 resets come from NSE's own previous close.
- **Manual events:** 23 events missing from NSE's lists are added by hand, each with a public source (`corporate_actions_manual.csv`).

Every adjustment is logged with its source.

**Checks.**
- **Known events:** 11 known splits and bonuses come out as ordinary days, between −5.3% and +10.6%.
- **Demergers:** 7 known demergers come out at 0.0%.
- **Large moves:** among the 600 most-traded stocks, the only daily moves above ±50% left are real events (Yes Bank 2020, Jet Airways 2019, Infibeam 2018, …) plus two illiquid non-members.

## How membership is built and checked

Changes are parsed from the press releases and resolved to stable stock ids. Then:

- **Walking back:** starting from each official list, the walk goes back to the previous one.
- **Contradictions:** an announcement that contradicts the lists is dropped (19, mostly the March 2020 review that COVID postponed to June).
- **Unannounced changes:** a change with no announcement is inferred and flagged in the `note` column (6 of 1,750, e.g. Prism Johnson's exit between Feb 2024 and Jun 2025). Its date can be off by at most the gap between two lists.
- **Strict rebuild:** a rebuild from today's list must be consistent at every step, with the index size within 500 ± 5.

**Result:** the rebuilt membership matches the 19 official lists **99.86% on average (worst 99.2%, ~4 of 500 stocks)**. On a typical day about 500 members have a price.

## Known limitations and the rules used

1. **Price returns, not total returns.** Ordinary cash dividends are not added back. This understates high-yield stocks by roughly 1–2% a year. Two very large special dividends (Strides 2013, Majesco 2020) are adjusted.
2. **Before 2014 the universe is less certain.** There is no official list before Jan 2014 to check against, and the index size dips to 494–499 in 2010. **Backtests start in 2014.** 2010–2013 is used only as feature history.
3. **Stocks that stop trading.** Since 2014, 32 index members (or stocks within 60 sessions of leaving the index) stopped trading. Almost all were mergers, schemes or voluntary delistings: the 2017 SBI associate banks, the 2019–20 PSU bank mergers, HDFC, Mindtree, Hexaware.
   **Rule:** a forward return runs to the earlier of the horizon and the last trade, and then holds cash at the last price. Labels that run past the end of the data are left missing, not truncated. Headline results are re-run with −30% and −100% terminal returns for exits that no corporate action explains.
4. **Liquidity is thin early on.** The median member traded about ₹2–5 crore a day in 2011–2016, against ₹60–70 crore in 2024–26. Cost assumptions must scale with liquidity.
5. **REITs/InvITs** (EMBASSY, BIRET, BAGMANE) recently entered the official list. They trade outside the equity series, so they have no prices here and fall out of the universe.
6. **Suspensions.** A return can span a long trading gap; the data report counts these. Within the top 500 they are rare.
7. **"Permitted to Trade" securities.** Some BSE-listed companies traded on NSE only under NSE's "Permitted to Trade" category. NSE withdrew it from 26 Oct 2023 (circular NSE/CML/58560), so GOODYEAR, GRAUWEIL, KENNAMET, KIRLFER, KOVAI and NOVARTIND have no NSE rows from 2023-10-26 until 2026-04-20 (when they reappear). KIRLFER left the Nifty 500 on the same date, which the membership file records. The gap is real, not a data error.

## Reproduce

```
python scripts/fetch_bhavcopy.py && python scripts/fetch_pr_archive.py && python scripts/fetch_reference.py
python scripts/probe_index_releases.py && python scripts/collect_index_releases.py
python scripts/cache_raw.py          # raw files -> small parquet chunks (resumable)
python scripts/build_prices.py       # adjusted prices, audits, symbol table
python scripts/build_membership_events.py && python scripts/check_membership.py
python scripts/data_report.py
```

In Colab, only the fetch and cache steps need NSE's websites; everything after runs anywhere in minutes.
