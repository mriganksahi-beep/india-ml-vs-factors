# Investigation 5: tradability net of Indian costs

Development period only (signal dates 2016-01-01 to 2023-12-29, out-of-sample walk-forward scores). The holdout was not loaded.
Code: `src/imvf/research/portfolios.py`, `scripts/run_portfolios.py`, `tests/test_portfolios.py`. Tables: the CSVs in this folder.

## Design

- **Universe:** point-in-time Nifty 500, 991,298 stock-days, 500–501 names per rebalance.
- **Signals:** `lgbm_20`, `ridge_20` (out-of-sample scores), `blend` (pre-specified baseline blend, matches `run_baselines` exactly), `momentum` (mom_12_1).
- **Rebalance:** every 20th session (offset 0 headline; all 20 offsets as robustness). Deciles of each day's universe, equal weight. Ties broken by stock_id (`rank(method="first")`). Period return = panel `fwd_20` label (entry close t+1, exit close t+21).
- **Benchmark:** equal weight of the whole universe on the rebalance date, charged no costs.
- **Turnover:** one-sided, Σ|w_new − w_old_drifted| / 2. **Cost:** Σ|Δw| × `cost_per_side(bucket, scenario)`, bucket on the trade day (fallback: last earlier bucket for 19,664 lookups, mostly sells of index leavers; "low" for 9). First period built from cash; final sale not charged.
- **Metrics:** annualised = mean per period × 12.6; Sharpe with no risk-free rate; CIs by `block_bootstrap_ci` (block 6 periods, 2,000 resamples).
- **Break-even:** the multiple of base cost, and the flat per-side cost, at which mean net return is zero.

## Findings (numbers only)

Offset 0: 98 periods, rebalances 2016-01-01 to 2023-11-02. Equal-weight universe: 15.6%/yr, vol 23.1%, Sharpe 0.67, max drawdown −52.5%.

### Mean 20-day return by decile, gross

| decile | lgbm_20 | ridge_20 | blend | momentum |
|---|---|---|---|---|
| 1 | −0.12% | 0.05% | 0.11% | 0.14% |
| 2 | 0.94% | 0.79% | 0.92% | 0.74% |
| 5 | 1.22% | 1.26% | 1.19% | 1.47% |
| 8 | 1.93% | 1.48% | 1.77% | 1.81% |
| 9 | 1.72% | 1.78% | 1.44% | 1.74% |
| 10 | 1.99% | 1.84% | 1.70% | 1.89% |
| universe | 1.24% | 1.24% | 1.24% | 1.24% |

Top-decile one-sided turnover per rebalance: lgbm 0.675, ridge 0.485, blend 0.645, momentum 0.291 (random book 0.900).

### Headline: long-only top decile minus universe, annualised

| signal | gross | net half | **net base [95% CI]** | net double | net-base Sharpe [CI] | hit rate | max DD | break-even |
|---|---|---|---|---|---|---|---|---|
| lgbm_20 | 9.5% | 6.4% | **3.3% [−2.5, 9.1]** | −2.9% | 0.40 [−0.30, 1.14] | 0.50 | −20.4% | 1.53× = 0.56%/side |
| ridge_20 | 7.6% | 5.5% | **3.5% [−3.7, 10.6]** | −0.7% | 0.33 [−0.34, 1.07] | 0.55 | −26.9% | 1.83× = 0.62% |
| blend | 5.8% | 2.2% | **−1.4% [−6.2, 3.1]** | −8.6% | −0.24 [−1.10, 0.53] | 0.50 | −20.7% | 0.81× = 0.36% |
| momentum | 8.2% | 7.2% | **6.1% [−1.4, 13.7]** | 4.0% | 0.60 [−0.14, 1.42] | 0.55 | −15.8% | 3.85× = 1.12% |

Gross excess Sharpe [CI]: lgbm 1.16 [0.43, 2.03], ridge 0.73 [0.05, 1.57], blend 1.00 [0.17, 1.83], momentum 0.81 [0.08, 1.64].
Average base cost per side paid by the top decile: lgbm 0.36%, ridge 0.34%, blend 0.44%, momentum 0.29% (bucket rates: high 0.18%, mid 0.28%, low 0.53%).

### Long-only top decile, absolute, net base

| | lgbm_20 | ridge_20 | blend | momentum |
|---|---|---|---|---|
| annual return | 18.9% | 19.0% | 14.2% | 21.7% |
| Sharpe [CI] | 1.00 [0.29, 1.98] | 1.15 [0.43, 2.28] | 0.68 [0.02, 1.61] | 0.88 [0.19, 1.85] |
| max drawdown | −31.3% | −25.0% | −44.1% | −37.8% |

### Long-short, top minus bottom decile (theoretical: cash equities can't be shorted in India)

| | gross | Sharpe gross | net base | Sharpe net base [CI] | net double | max DD (base) | break-even |
|---|---|---|---|---|---|---|---|
| lgbm_20 | 26.5% | 1.30 | 16.2% | 0.79 [0.08, 1.52] | 5.9% | −40.5% | 2.57× = 0.92% |
| ridge_20 | 22.6% | 0.94 | 14.7% | 0.61 [−0.07, 1.34] | 6.7% | −46.3% | 2.85× = 0.96% |
| blend | 20.1% | 1.49 | 8.6% | 0.64 [−0.17, 1.44] | −2.9% | −28.5% | 1.75× = 0.61% |
| momentum | 22.0% | 0.93 | 17.0% | 0.72 [−0.02, 1.67] | 12.1% | −47.4% | 4.45× = 1.45% |

### By year: net long-only excess at base costs (sum of period excesses)

| year | universe | lgbm_20 | ridge_20 | blend | momentum |
|---|---|---|---|---|---|
| 2016 | +9.9% | +7.0% | +2.9% | −3.7% | −9.2% |
| 2017 | +38.5% | −4.6% | −1.9% | −5.3% | +22.9% |
| 2018 | −31.9% | +10.3% | +22.3% | −0.8% | +5.5% |
| 2019 | +4.2% | +12.1% | +10.3% | +6.4% | +15.8% |
| 2020 | +30.2% | −4.3% | −8.6% | −7.8% | −3.3% |
| 2021 | +35.7% | +0.5% | +0.5% | +3.3% | +11.1% |
| 2022 | +4.1% | +5.4% | +6.2% | −2.1% | −6.8% |
| 2023 (to Nov 2) | +30.5% | −0.8% | −4.9% | −0.8% | +11.4% |

2018–19 give lgbm +22.4 of its +25.6 total, and ridge +32.6 of its +26.8. Every long-short lost money net in 2020 (momentum −28.9%).

### Most liquid third only (deciles formed within the tercile, ~17 names)

| signal | gross excess vs tercile | **net base [CI]** | Sharpe net [CI] | turnover | break-even |
|---|---|---|---|---|---|
| lgbm_20 | 4.4% | **1.3% [−5.5, 8.6]** | 0.12 [−0.58, 0.84] | 0.690 | 1.39× |
| ridge_20 | 2.9% | **0.5% [−7.3, 8.6]** | 0.04 [−0.60, 0.73] | 0.522 | 1.21× |
| blend | 7.3% | **3.9% [−2.8, 10.8]** | 0.38 [−0.27, 1.08] | 0.739 | 2.12× |
| momentum | 7.4% | **5.8% [−3.7, 14.7]** | 0.41 [−0.26, 1.08] | 0.324 | 4.78× |

### All 20 start offsets

| signal | net base excess min / median / max | Sharpe range | offsets > 0 | long-short net Sharpe |
|---|---|---|---|---|
| lgbm_20 | 1.35% / 3.36% / 7.69% | 0.17–0.92 | 20/20 | 0.65–0.89 |
| ridge_20 | 0.40% / 1.88% / 3.47% | 0.04–0.33 | 20/20 | 0.38–0.67 |
| blend | −1.86% / −0.17% / 2.36% | −0.31–0.36 | 9/20 | 0.50–0.94 |
| momentum | 4.51% / 6.30% / 8.45% | 0.43–0.85 | 20/20 | 0.49–0.83 |

Offset 0 is ridge's best start date.

### Sensitivities

- **Terminal value** (holdings whose label runs past the stock's last trade: at most one per top decile; 8 in the universe over 98 rebalances). Net base excess under cash rule / −30% / −100%: lgbm 3.30 / 3.37 / 3.51%; ridge 3.45 / 3.43 / 3.40%; blend −1.39 / −1.40 / −1.44%; momentum 6.08 / 6.16 / 6.30%. Penalising the portfolio only, worst case is ridge at −100%: 3.19%.
- **Tie-breaks (lgbm, 10 random seeds):** net excess 2.99–3.41% (default 3.30%), Sharpe 0.36–0.41. ridge has no ties.

## Interpretation (kept separate)

- **After costs, the realistic long-only result is a null.** Every signal's net excess-over-universe CI includes zero. At double costs only momentum stays positive.
- **The ML models don't beat momentum once turnover is paid for.** LightGBM has the best gross excess (9.5% vs 8.2%) but trades 2.3× as much, so it breaks even at 1.5× base costs against momentum's 3.8×. LightGBM and ridge are indistinguishable net, as in the IC results.
- **Most of the long-short spread is in the bottom decile, which can't be shorted.** The tradable gross excess (9.5%) is about a third of the long-short gross (26.5%).
- **The edge lives in 2018–19 and in less-liquid names.** Within the most liquid third, ML net excess is 0.5–1.3%/yr.
- **What the ML top deciles offer is a smaller drawdown (−25 to −31% vs −53%), not excess return**, consistent with their low-volatility and 52-week-high loadings.
- **The blend fails on turnover:** best gross long-short Sharpe (1.49), but the one-month reversal leg churns the book.
- **Suspicion rule not triggered:** highest net long-short Sharpe 1.06 (blend, half costs); highest net long-only excess 7.2%/yr (momentum, half costs).

## Validation, shown not claimed

1. **Coverage.** 99 rebalances at offset 0; 2023-12-01 dropped for every signal (label would end after the development boundary), leaving 98 contiguous periods. The code raises if a label is missing inside a kept period or a kept period follows a dropped one. 50–51 names per decile (momentum 47–50: up to 24 names a period lack 252 days of history and are left out of its deciles but kept in the benchmark). Signal coverage: lgbm, ridge, blend 100%; momentum 97.99%.
2. **Spot-check (lgbm_20, 2018-06-05).** Independent re-sort on (score, stock_id) gives the same 51 names (8 tied scores that day). Hand return from `prices.parquet`, entry 2018-06-06, exit 2018-07-04: −2.41141479%, identical to the pipeline. Turnover by explicit loop (19 names kept): 0.6391855011 both ways; base cost 0.0050617831 both ways. Momentum top-minus-bottom spread 1.75% per period here vs 1.72% in investigation 2.
3. **Leakage.** Asserted for every period: entry t+1, exit t+21, each period starts where the last ended. Scores' test_year equals the date's year on all 991,298 rows. Last rebalance (2023-11-02) exits 2023-12-04, inside development. Placebo (lgbm shuffled within day): long-short gross −2.9%/yr [−7.0, +1.2]; top-decile excess −1.2%/yr [−4.8, +2.4].
4. **Universe.** All 39,209 held stock-dates lie inside a membership spell (asserted). MBLINFRA (spell 2015-02-02 to 2016-04-01) was in the ridge bottom decile on 2016-03-31 and never held after exit, though it traded 1,919 more sessions. SBBJ (merged into SBI), ridge top decile from 2017-02-17: entry 735.10, last trade 2017-03-15 at 771.85, hand return 4.9993% = label, so the cash rule was applied.

## Surprises and incidental observations

- LightGBM scores are heavily tied in some years: ~28 distinct values per day in 2021 (the one-tree model), ~272 in 2016. lgbm turnover jumps to 0.84 in 2021.
- Deciles 2–9 are only loosely ordered (lgbm decile 8 > 9; momentum 5 > 6).
- A single-offset backtest overstates ridge.
- Index exits barely matter at 20-day rebalancing.
- ML top deciles are only modestly stickier than a random book (0.675 vs 0.90).

## Open questions

1. A turnover buffer (hold until a name leaves the top two deciles) is the obvious lever — costs take 6.2 of lgbm's 9.5 points. Not pre-specified: it would be a new logged trial.
2. Capacity is untested (costs are flat per bucket, no size-vs-volume term).
3. For the deflated Sharpe: only 16 of the 30 logged rows are independent configurations (4 signals × 4 portfolios); 14 are robustness or stress runs.
4. The benchmark pays no costs, which slightly flatters it.
5. Price returns only; dividends excluded.
6. Write a tie rule into `docs/FROZEN_SPEC.md` before the holdout (matters only for LightGBM).
