# Investigation 7: robustness — models vs momentum, results without 2018–19, LightGBM validation block

Development period only (out-of-sample 2016–2023; 991,298 stock-days; 1,959 IC days). The holdout was not loaded.
Code: `src/imvf/research/robustness.py`, `scripts/run_robustness.py`, `tests/test_robustness.py`. Tables: CSVs and `validation_ABC.json` in this folder. New scores: `interim/research/scores_dev_val252.parquet` (`score_lgbm_20_val252`, `score_lgbm_20_fixed`).

## Scope

- **A.** Direct test: model minus momentum (mom_12_1), on daily 20d IC (identical days) and on net-base top-decile-minus-universe portfolio returns.
- **B.** The same headline metrics excluding signal dates in 2018–2019 (1,468 of 1,959 IC days; 73 of 98 offset-0 periods).
- **C.** LightGBM retrained with a 252-session validation block (pre-specified: 126), and a fixed 22-round variant (median of the original best iterations, no early stopping). These are new trials, not replacements.
- Bootstrap: block 60 days for ICs, 6 periods for portfolios, block 20 within single years; 2,000 resamples, seed 20261207. Offset average = period k averaged across all 20 offsets (staggered 20-tranche book).

## Findings (numbers only)

### A. Models vs momentum, daily 20d IC (identical 1,959 days)

| comparison | period | model IC | mom IC | diff [95% CI] | share of days > 0 |
|---|---|---|---|---|---|
| lgbm_20 − mom | 2016–23 | 0.0718 | 0.0606 | **+0.0112 [−0.0098, +0.0327]** | 0.533 |
| ridge_20 − mom | 2016–23 | 0.0737 | 0.0606 | **+0.0131 [−0.0088, +0.0352]** | 0.547 |
| lgbm_20 − mom | ex 2018–19 | 0.0522 | 0.0449 | +0.0073 [−0.0193, +0.0326] | 0.514 |
| ridge_20 − mom | ex 2018–19 | 0.0470 | 0.0449 | +0.0020 [−0.0242, +0.0286] | 0.505 |

By year, lgbm − mom: 2016 +0.020, 2017 −0.020, 2018 +0.038, 2019 +0.008, 2020 +0.041 [+0.014, +0.068], 2021 −0.026, 2022 +0.060 [+0.002, +0.123], 2023 −0.035.
By year, ridge − mom: +0.022, −0.028, +0.082 [+0.034, +0.127], +0.011, +0.029, −0.033, +0.060, −0.042.

### A. Portfolio: net-base top decile minus universe, model minus momentum, annualised

| comparison | offset 0 (98 periods) | average of 20 offsets | per-offset min / median / max | offsets > 0 |
|---|---|---|---|---|
| lgbm − mom | **−2.8% [−11.0, +4.9]** | −2.9% [−9.9, +4.3] | −5.2 / −3.0 / −0.3% | 0/20 |
| ridge − mom | **−2.6% [−10.4, +5.4]** | −4.6% [−12.2, +3.3] | −7.6 / −4.5 / −1.0% | 0/20 |

### B. Full period vs excluding 2018–19

| metric | signal | 2016–23 | ex 2018–19 |
|---|---|---|---|
| raw IC 20d | lgbm_20 | 0.0718 [0.045, 0.098] | **0.0522 [0.026, 0.079]** |
| | ridge_20 | 0.0737 [0.043, 0.105] | **0.0470 [0.016, 0.078]** |
| | momentum | 0.0606 [0.032, 0.089] | 0.0449 [0.013, 0.075] |
| | blend | 0.0478 [0.029, 0.067] | 0.0400 [0.019, 0.061] |
| residual IC, 4 base controls | lgbm_20 | 0.0365 [0.025, 0.049] | **0.0317 [0.018, 0.045]** |
| | ridge_20 | 0.0232 [0.008, 0.038] | **0.0155 [−0.002, 0.032]** |
| net-base excess, offset 0 | lgbm_20 | 3.3% [−2.5, 9.1] | **0.6% [−5.6, 7.0]** |
| | ridge_20 | 3.5% [−3.6, 10.6] | −1.0% [−8.5, 6.3] |
| | momentum | 6.1% [−1.4, 13.7] | 4.5% [−4.7, 13.8] |
| | blend | −1.4% [−6.2, 3.1] | −2.8% [−8.9, 3.1] |
| net-base excess, avg of 20 offsets | lgbm / ridge / mom / blend | 3.6 / 1.9 / 6.5 / 0.2% | 0.9 / −3.1 / 5.2 / −2.0% |

### C. LightGBM validation block and stopping rule (new trials)

| series | 20d IC [CI] | diff vs original lgbm_20, same days [CI] |
|---|---|---|
| original (val 126, pre-specified) | 0.0718 [0.045, 0.098] | n/a |
| **val 252** | **0.0706 [0.044, 0.097]** | **−0.0012 [−0.0057, +0.0031]** |
| fixed 22 rounds | 0.0716 [0.044, 0.099] | −0.0002 [−0.0026, +0.0022] |

| year | trees val126 → val252 | distinct scores/day val126 / val252 / fixed22 | IC val126 / val252 / fixed22 | rank corr val252 vs original |
|---|---|---|---|---|
| 2016 | 5 → 12 | 272 / 437 / 491 | 0.042 / 0.038 / 0.044 | 0.68 |
| 2017 | 31 → 14 | 500 / 443 / 494 | 0.056 / 0.056 / 0.059 | 0.86 |
| 2018 | 30 → 26 | 497 / 497 / 488 | 0.119 / 0.131 / 0.117 | 0.92 |
| 2019 | 14 → 74 | 453 / 500 / 486 | 0.142 / 0.131 / 0.141 | 0.90 |
| 2020 | 146 → 66 | 501 / 500 / 488 | 0.040 / 0.038 / 0.038 | 0.94 |
| **2021** | **1 → 7** | **28.5 / 422 / 481** | 0.059 / 0.057 / 0.058 | 0.76 |
| 2022 | 40 → 23 | 501 / 493 / 492 | 0.074 / 0.072 / 0.072 | 0.95 |
| 2023 | 13 → 70 | 466 / 501 / 494 | 0.042 / 0.041 / 0.043 | 0.91 |

## Interpretation (kept separate)

- **ML vs momentum is a null at both levels.** On IC the models lead momentum by +0.011–0.013 with CIs including zero; without 2018–19 the lead is +0.002 to +0.007. After costs the ML books trail momentum by about 3–5%/yr at every start offset (CIs include zero; the 20 offsets overlap heavily, so 0/20 is not independent evidence).
- **2018–19 carry the models' margin over momentum, not the LightGBM residual.** Without those years LightGBM's residual IC barely moves (0.037 → 0.032, CI clear of zero); ridge's falls to 0.016 with a CI including zero. That residual is still mostly known features in nonlinear form (investigation 2: 0.016 against all inputs, floor ~0.012).
- **Without 2018–19, long-only ML net excess is about zero** (lgbm +0.6–0.9%, ridge −1.0 to −3.1%); momentum keeps 4.5–5.2% with a wide CI.
- **Caveat on B:** only evaluation days are excluded; the 2020–23 models were trained on data including 2018–19.
- **The headline IC does not depend on the early-stopping setup.** The 2021 one-tree model was not hurting IC. Per-year scores change a lot (rank corr 0.68–0.95) while IC barely moves — consistent with the models re-blending the same few known factors.
- **The 252 block matters for ties, not IC** (2021: 28 → 422 distinct scores a day), so it is relevant to turnover and tie-breaking in investigation 5.

## Validation, shown not claimed

1. **Coverage.** lgbm/ridge/blend scores 100% of test-year rows; momentum 97.987% (19,958 NaN rows excluded pair by pair inside `daily_ic`); fwd_20 98.94%. Same 1,959 IC days for every signal, none dropped for <100 names. Recomputed daily ICs equal the stored ones exactly (max diff 0.0). val252/fixed22 scores cover all 991,298 rows. 2.01% of rows had a control filled with 0.5 in residualisation.
2. **Spot-checks.** 2019-07-01, scipy `spearmanr`: lgbm 0.35700 (n=500), ridge 0.34483, momentum 0.27933 (n=490); lgbm − mom 0.0776773071 equals the pipeline. val252 IC that day: scipy 0.3189616598 = pipeline. **Mirror check:** a val-126 refit of 2021 through the new loop reproduces the stored `score_lgbm_20` on all 124,000 rows (max diff 0.0, 1 tree).
3. **Leakage (val252, test year 2021).** Train signals 2014-01-01..2019-11-29, last label exit 2019-12-31; validation signals 2020-01-01..2020-12-01, last label exit 2020-12-31; test starts 2021-01-01; 21-session purge both sides. `assert_purged` held on all 8 splits; `assert_scores_out_of_sample` passed against both window sets.
4. **Universe.** UNITECH (membership ends 2018-09-28): 679 scored rows in the new scores, last 2018-09-27, none on or after exit, though it traded 1,300 more sessions. The A/B frame matched 991,298 of 991,298 rows.

## Surprises and incidental observations

- The val252 window for 2016 trains on only ~11 months (dev panel starts 2014), so that year's comparison is confounded.
- The val252 block for 2021 covers all of 2020, crash included; early stopping still keeps only 7 trees. Validation loss is not a stable stopping signal under either block.
- Trees kept swing widely with block length (2019: 14 → 74; 2020: 146 → 66) with almost no IC change.
- Ridge alpha with the 252 block went to 1000 in 6 of 8 years: the grid is inert, as before.
- ML minus momentum is negative in 2017, 2021 and 2023 at IC and portfolio level: when momentum works well, it beats the models.
- B splices 2017-12-29 to 2020-01-01; bootstrap blocks crossing the splice treat the sides as adjacent.

## Open questions

1. Does LightGBM's residual and its lead over momentum survive within liquidity terciles without 2018–19?
2. Is the all-inputs cubic residual (0.016) stable without 2018–19? Not computed.
3. Should `docs/FROZEN_SPEC.md` fix the validation length or stopping rule? IC is indifferent; tie structure and turnover are not.
4. The deflated Sharpe in investigation 6 has been re-run with these 2 new configurations (N_independent 53); see `results/stability/REPORT.md`.
