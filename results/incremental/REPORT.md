# Investigations 2 (incremental value) and 4 (where)

## Scope and design

- **Data:** development period, test years 2016–2023. That is 991,298 point-in-time Nifty 500 stock-days, matched one-to-one with the out-of-sample scores.
- **Blend:** imported from `scripts/run_baselines.py` (identical to wave 1).
- **Residual IC.** Each day:
  - percentile-rank the score;
  - regress it, with an intercept, on the percentile ranks of the controls (missing control ranks set to 0.5);
  - residual IC = Spearman IC of the residual with fwd_h, with a block-bootstrap CI (block 60).
- **Control sets.**
  - **Base:** momentum, −rev_1m, −vol_60, illiq_60.
  - **Extended:** base + high_52w, ma_200, max_ret_21.
- **Code:** `scripts/run_incremental.py`, `src/imvf/research/incremental.py`, `tests/test_incremental.py`.

## Findings (numbers only)

### Residual IC, mean [95% CI] (`residual_ic_summary.csv`)

| score | h | raw IC | residual, base | R² base | residual, extended | R² ext |
|---|---|---|---|---|---|---|
| **lgbm_20** | 20 | 0.0718 | **0.0365 [0.0245, 0.0487]** | 0.49 | 0.0311 [0.0223, 0.0401] | 0.62 |
| **ridge_20** | 20 | 0.0737 | **0.0232 [0.0079, 0.0377]** | 0.74 | 0.0171 [0.0095, 0.0251] | 0.87 |
| lgbm_5 | 5 | 0.0674 | 0.0340 | 0.58 | 0.0326 | 0.63 |
| ridge_5 | 5 | 0.0667 | 0.0276 | 0.73 | 0.0274 | 0.78 |
| lgbm_60 | 60 | 0.0920 | 0.0501 | 0.50 | 0.0327 | 0.64 |
| ridge_60 | 60 | 0.1007 | 0.0320 | 0.76 | 0.0138 | 0.94 |
| blend (positive control) | 20 | 0.0478 | 0.0026 [−0.0063, 0.0109] | 0.89 | 0.0065 | 0.89 |

### How far the residual falls as the controls widen (20d, `residual_ic_diagnostics.csv`)

| controls | lgbm_20 | ridge_20 | blend |
|---|---|---|---|
| base, linear (headline) | 0.0365 | 0.0232 | 0.0026 |
| base, cubic in ranks | 0.0297 | 0.0270 | 0.0070 |
| extended, linear | 0.0311 | 0.0171 | 0.0065 |
| extended, cubic | 0.0235 | 0.0210 | 0.0081 |
| all 10 model inputs, linear | 0.0247 [0.016, 0.033] | 0.0116 [0.001, 0.023] | 0.0085 |
| all 10 model inputs, cubic | 0.0162 [0.010, 0.023] | 0.0144 [0.006, 0.023] | 0.0089 |

### By year (20d, base controls)

| year | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|
| lgbm residual | 0.037 | 0.019 | 0.052 | 0.050 | 0.034 | 0.027 | 0.055 | 0.018 |
| ridge residual | 0.023 | −0.005 | 0.073 | 0.019 | 0.018 | 0.002 | 0.058 | −0.004 |

LightGBM with extended controls is positive in all 8 years (0.020–0.043).

### Against the pre-specified blend, same days, 20d

| | IC minus blend [95% CI] |
|---|---|
| lgbm | +0.024 [+0.004, +0.047] |
| ridge | +0.026 [+0.001, +0.054] |

The blend's IC on these days is 0.048.

### Where (investigation 4)

**By liquidity tercile, 20d IC (low / mid / high):**

| | low | mid | high |
|---|---|---|---|
| lgbm | 0.088 | 0.081 | 0.047 |
| ridge | 0.091 | 0.078 | 0.051 |
| blend | 0.065 | 0.064 | 0.053 |

**By horizon (5 / 20 / 60d), matching models:**

| | 5d | 20d | 60d |
|---|---|---|---|
| lgbm | 0.067 | 0.072 | 0.092 |
| ridge | 0.067 | 0.074 | 0.101 |
| blend | 0.033 | 0.048 | 0.055 |

The 20d lgbm score against fwd_5 / fwd_20 / fwd_60 gives 0.053 / 0.072 / 0.102, so its IC rises with horizon rather than decaying.

### Suspicion checks (lgbm residual, 20d)

- Residual shuffled within each day: 0.0001.
- Residual one session staler: 0.0354.
- Without labels where |fwd_20| > 50%: 0.0368.
- Non-overlapping days: t = 4.6–5.9 over all 20 offsets.

## Interpretation (kept separate)

1. **The residual against the four baselines is real (not a bug), but it is not new information.** Both models carry information beyond a linear combination of the four protocol baselines, and it comes from the other known price/volume features and their shapes:
   - Ridge is exactly linear in its 10 input ranks (R² = 1.000 on the raw score), so its residual is entirely the six other known features.
   - LightGBM's residual falls step by step as the controls widen: 0.037, then 0.031 (extended), 0.025 (all 10 inputs), 0.016 (all 10, cubic).
   - That last figure sits at the method's floor (next point).
2. **The residual-IC method has a floor of about 0.01–0.014, not zero.** Ranking the score before regressing it on ranks is itself nonlinear: ridge shows 0.012–0.014 against its own inputs. So a residual of about 0.01 must not be read as new information.
3. **LightGBM's larger base residual is not extra skill.** It is less aligned with the baselines (R² 0.49 vs 0.74), with the same total IC as ridge (investigation 3: difference −0.002).
4. **The models beat the pre-specified blend by about 0.025, with CIs just above zero.** The blend carries two dead components; against momentum alone the margin is about 0.01.
5. **Where:** the models' extra IC sits in the low and mid liquidity terciles. In the most liquid third they are no better than the blend, and the less liquid names cost 0.28–0.53% per side to trade.
6. **The signal is slow:** IC rises with horizon.

## Validation, shown not claimed

1. **Coverage:** 991,298 rows matched with 0 unmatched. 2.01% of rows have at least one baseline rank filled (mostly momentum on new listings). 0 days skipped.
2. **Spot-check (2019-07-01, 500 rows), by an independent route** (scipy `rankdata` + `numpy.linalg.lstsq`):
   - the residual matches the pipeline to 4e-16;
   - scipy Spearman equals the pipeline residual IC (lgbm 0.1324225457, ridge 0.0709246037);
   - R² 0.648428 on both routes.
3. **Leakage:**
   - the day's residual, recomputed from that day's rows alone, matches the full run to 3e-16;
   - a unit test changes every other day's data and the day's residuals stay identical;
   - `test_year == date.year` is asserted on all rows, plus the out-of-sample check on all 24 windows.
4. **Universe:**
   - JPASSOCIAT (exit 2019-09-27): last row 2019-09-26, none after, although it traded 1,057 more sessions;
   - UNITECH (exit 2018-09-28): last row 2018-09-27, none after.

## Surprises and incidental observations

- **The residual-IC floor** (point 2 above) needs stating whenever a residual IC is quoted.
- **LightGBM 2021 is a one-tree model** with about 28 distinct scores a day, yet its residual is still 0.027.
- **Ridge's residual is concentrated in 2018 and 2022** and is negative in 2017 and 2023; LightGBM's is steadier across years.
- **The 20d scores predict 60-day returns as well as the dedicated 60d models.**
- **Trial log:** 55 rows added, of which 23 are controls or re-evaluations (flagged in the notes). Investigation 6 should not count those as independent trials.

## Open questions

1. A direct daily-difference test of lgbm_20 against momentum alone.
2. Residual IC within liquidity terciles.
