# Investigation 2 (baseline half): IC of the baseline factors

Development period only: signal dates 2014-01-01..2023-12-29, 2,472 sessions, 1,237,286 point-in-time Nifty 500 stock-days. The holdout was not loaded.

- Produced by `scripts/run_baselines.py` (deterministic: seeded bootstrap).
- Headline: mean daily Spearman IC with a 95% circular block-bootstrap CI (block 60, 2,000 resamples).
- Label `fwd_h`: close t+1 to close t+1+h.

**Signals.**
- **Baselines:** momentum = mom_12_1, reversal = −rev_1m, low_vol = −vol_60, illiquidity = illiq_60.
- **blend:** mean of the four daily cross-sectional z-scores, clipped at ±3, averaging whichever inputs are available.
- **`diag_*`:** the raw canonical features. Diagnostic only.

## Findings (numbers only)

### Pre-specified signals: mean IC [95% CI]

| signal | 5d | 20d (headline) | 60d |
|---|---|---|---|
| momentum | 0.041 [0.027, 0.055] | **0.060 [0.032, 0.086]** | 0.084 [0.043, 0.122] |
| reversal | 0.011 [0.001, 0.021] | **0.003 [−0.014, 0.020]** | −0.026 [−0.048, −0.006] |
| low_vol | 0.045 [0.033, 0.058] | **0.053 [0.028, 0.078]** | 0.068 [0.025, 0.109] |
| illiquidity | −0.023 [−0.032, −0.012] | **−0.010 [−0.028, 0.010]** | 0.002 [−0.026, 0.031] |
| blend | 0.036 [0.027, 0.045] | **0.052 [0.035, 0.069]** | 0.060 [0.035, 0.083] |

- Days: 2,466 / 2,451 / 2,411 (5 / 20 / 60). That is 2,472 minus the h+1 purged sessions at the end.
- Share of days with a positive 20d IC: momentum 0.67, reversal 0.50, low_vol 0.59, illiquidity 0.42, blend 0.69.

### Diagnostics (raw feature sign)

| | 20d IC | 60d IC |
|---|---|---|
| high_52w | 0.063 [0.034, 0.091] | 0.101 [0.057, 0.143] |
| ma_200 | 0.047 [0.024, 0.071] | 0.082 [0.050, 0.116] |
| adv_trend | 0.019 [0.004, 0.036] | |
| adv_60 | 0.003 | |
| rev_1w | −0.013 | |
| max_ret_21 | −0.036 [−0.051, −0.022] | |

### 20d by calendar year (CI: block 20 within the year)

| year | momentum | low_vol | reversal | illiquidity | blend |
|---|---|---|---|---|---|
| 2014 | +0.039 | +0.081 | −0.050 | +0.032 | +0.064 |
| 2015 | +0.078 | +0.049 | +0.007 | +0.012 | +0.070 |
| 2016 | +0.022 | +0.045 | +0.015 | −0.025 | +0.026 |
| 2017 | +0.076 | +0.026 | +0.001 | +0.004 | +0.062 |
| 2018 | +0.081 | +0.137 | +0.009 | −0.081 | +0.040 |
| 2019 | +0.134 | +0.110 | +0.020 | −0.035 | +0.102 |
| 2020 | −0.001 | +0.043 | +0.020 | −0.010 | +0.038 |
| 2021 | +0.085 | +0.009 | +0.009 | +0.035 | +0.069 |
| 2022 | +0.014 | +0.046 | −0.005 | −0.008 | +0.023 |
| 2023 (to Nov 29) | +0.077 | −0.018 | +0.009 | −0.029 | +0.022 |

- Blend: positive point estimate in 10 of 10 years; its CI excludes zero in 6.
- Momentum: positive in 9 of 10 years.

### 20d within liquidity terciles (daily IC inside the bucket, about 167 names a day)

| signal | low | mid | high |
|---|---|---|---|
| momentum | 0.080 [0.056, 0.104] | 0.054 [0.025, 0.080] | 0.047 [0.012, 0.080] |
| reversal | 0.005 | 0.009 | −0.004 |
| low_vol | 0.062 [0.038, 0.085] | 0.053 [0.030, 0.075] | 0.043 [0.007, 0.080] |
| illiquidity | −0.021 [−0.038, −0.005] | −0.009 | −0.010 |
| blend | 0.069 [0.051, 0.085] | 0.060 [0.040, 0.079] | 0.054 [0.026, 0.080] |

### 20d on non-overlapping signal days (every 20th session, 123 days, ordinary t-statistic)

| signal | mean IC | t | range over all 20 start offsets |
|---|---|---|---|
| momentum | 0.063 | 4.10 | 0.058–0.063 |
| reversal | 0.008 | 0.66 | −0.012–0.015 |
| low_vol | 0.053 | 3.68 | 0.050–0.057 |
| illiquidity | −0.009 | −0.90 | −0.013 – −0.008 |
| blend | 0.056 | 5.38 | 0.044–0.056 |

### Suspicion checks (signals above 0.05 at 20d)

| check | momentum | low_vol | high_52w |
|---|---|---|---|
| base | 0.0602 | 0.0532 | 0.0633 |
| placebo: signal shuffled within each day | 0.0014 | −0.0014 | 0.0021 |
| signal one session staler | 0.0601 | 0.0526 | 0.0651 |
| without the 157 labels after a last trade | 0.0602 | 0.0533 | 0.0633 |
| without 7,554 labels where \|fwd_20\| > 50% | 0.0620 | 0.0569 | 0.0653 |

Momentum 20d forward return by decile, bottom to top: 0.42%, 1.11%, 1.21%, 1.38%, 1.41%, 1.59%, 1.81%, 1.89%, 2.00%, 2.14%. The ordering is monotone.

## Interpretation (kept separate)

- **Momentum and low volatility carry the signal.** They are significant at every horizon and in every liquidity tercile.
- **Reversal and illiquidity add nothing at 20 days.** One-month reversal is about zero, and at 60 days the sign flips to continuation. The Amihud illiquidity premium is absent; it is significantly negative at 5 days and in the least liquid tercile.
- **The blend gives weight to two dead components.** So at 20d it is no better than momentum alone, but it is steadier (non-overlap t = 5.4, positive every year).
- **The bar for the ML model is about 0.05–0.06 at 20 days.** The strongest single inputs are momentum-like (high_52w, ma_200, mom_12_1).
- **Edges are largest in the least liquid third, where trading costs the most.** IC here is gross of costs.
- **Price returns exclude dividends.** That biases against low_vol, so its IC is if anything understated.

## Validation, shown not claimed

1. **Coverage** (share of universe stock-days with a value): momentum 98.34%, everything else 99.1–100%.
   - 20,487 stock-days (1.66%) build the blend from fewer than 4 inputs, mostly because momentum needs 252 rows of history.
   - 11 rows have no liquidity bucket: new index entrants (CONCORDBIO, MANKIND, NSLNISP) with fewer than 50 days of trading, so adv_60 is undefined.
2. **Spot-check.** On 2016-08-10 and 2021-03-10, scipy `spearmanr` on that day's rows equals the pipeline IC exactly, for both momentum and the blend.
3. **Leakage.**
   - All blend inputs and the label were recomputed by hand from `prices.parquet` for RELIANCE (2018-06-29) and JPASSOCIAT (2017-11-15), using only rows dated on or before t. They match exactly.
   - The labels' entry and exit are sessions t+1 and t+21.
   - Shuffling the signal sends the IC to zero, and making the signal one session staler leaves the IC unchanged.
4. **Universe.** JPASSOCIAT left the index on 2019-09-27. It has 0 panel rows from that date, although it traded on 1,057 more sessions to 2023-12-29.

## Surprises and incidental observations

- **Momentum's IC was about 0 in 2020**: the COVID reversal. Its daily IC is left-skewed (median 0.077 against a mean of 0.060).
- **Low_vol was negative only in 2023** (−0.018), after peaking in 2018–19.
- **Illiquidity was strongly negative in 2018** (−0.081), the small/mid-cap sell-off. Here it behaves like a crash factor, not a premium.
- **adv_trend (rising turnover) is slightly positive**, and max_ret_21 (lottery-like stocks) is reliably negative.
- **The trial log holds 45 rows, 12 of which repeat a baseline.** Four diagnostics duplicate or sign-flip a baseline, each at three horizons. The deflated-Sharpe trial count must not treat them as independent.
- **`prices.parquet` stores adj_close as float32.** Cast to float64 when hand-checking.

## Open questions

1. How should investigation 6 count duplicate trials?
2. The residual-IC step should regress on the four baselines separately (as the protocol says), not on the blend.
3. Does any of this survive costs, given that the strongest effects sit where costs are about 0.53% per side?
