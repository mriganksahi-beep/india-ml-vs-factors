# Investigations 1 and 3: walk-forward LightGBM vs ridge on the same inputs

## Scope and design

- **Data:** development period only, 1,237,286 point-in-time Nifty 500 stock-days. Test years 2016–2023 (991,298 stock-days). The holdout was never opened.
- **Inputs:** the 10 canonical features, as daily percentile ranks.
- **Target:** the daily percentile rank of fwd_h.
- **Walk-forward:** expanding window. Validation is the 126 sessions before the test year. Purge by label-exit session: a gap of h+1 sessions (6, 21 and 61).
- **LightGBM:** as pre-specified, plus `force_col_wise=True`, which only makes runs deterministic.
- **Ridge:** alpha chosen on the validation block.
- **Code:** `src/imvf/research/models.py`, `scripts/run_models.py`; suspicion checks in `scripts/check_models.py`; tests in `tests/test_models.py`.

## Findings (numbers only)

**Out-of-sample mean daily IC, 2016–2023 [95% block-bootstrap CI]**

| model | 5d | 20d (headline) | 60d |
|---|---|---|---|
| LightGBM | 0.0674 [0.054, 0.082] | **0.0718 [0.045, 0.098]** | 0.0920 [0.055, 0.128] |
| ridge | 0.0667 [0.052, 0.083] | **0.0737 [0.043, 0.105]** | 0.1007 [0.055, 0.147] |
| **LightGBM − ridge** | +0.0007 [−0.003, 0.004] | **−0.0019 [−0.012, 0.007]** | −0.0087 [−0.027, 0.008] |

- Days: 1,974 / 1,959 / 1,919 (5d / 20d / 60d).
- Share of days with a positive 20d IC: LightGBM 0.665, ridge 0.640.
- Single features on the same 1,959 days, 20d: mom_12_1 0.0606, high_52w 0.0563, −vol_60 0.0504.

**20d IC by year**

| year | LightGBM | ridge | LightGBM − ridge |
|---|---|---|---|
| 2016 | 0.042 | 0.043 | −0.001 |
| 2017 | 0.056 | 0.049 | +0.007 |
| 2018 | 0.119 | 0.163 | −0.044 |
| 2019 | 0.142 | 0.145 | −0.003 |
| 2020 | 0.040 [−0.066, 0.159] | 0.028 | +0.012 |
| 2021 | 0.059 | 0.052 | +0.007 |
| 2022 | 0.073 | 0.074 | −0.000 |
| 2023 | 0.042 | 0.035 | +0.007 |

**LightGBM 20d**
- Trees kept by early stopping, 2016 to 2023: 5, 31, 30, 14, 146, 1, 40, 13.
- Share of gain: high_52w 0.28, vol_60 0.21, mom_12_1 0.12, illiq_60 0.09, others below 0.08 each.

**Ridge 20d**
- Coefficient signs are the same every year. Positive: momentum, high_52w, adv_trend, ma_200. Negative: vol_60, adv_60, illiq_60, rev_1w, rev_1m, max_ret_21.
- The alpha grid moves validation IC by at most 0.0067.

**How alike the two models are:** the mean daily rank correlation between their scores is 0.78 at 20d.

## Interpretation (kept separate)

- **Investigation 3 is a clean null.** Gradient boosting adds nothing over a linear model on these inputs. The CI on the 20d difference, −0.012 to +0.007, rules out any edge that would matter.
- **Both models mostly combine known factors.** The 52-week high, low volatility and momentum do most of the work, and the models' ~0.07 is only about 0.01–0.02 above the best single factor. Whether that gain is new information is investigation 2's residual-IC test.
- **The result depends on the period.** 2018–19, the small/mid-cap drawdown, supply about a third of the mean, and 2020 is indistinguishable from zero.

## Validation, shown not claimed

1. **Coverage.** All six scores exist on 100% of test rows.
   - Ridge fills missing inputs with 0.5 on: mom_12_1 2.0%, high_52w 1.1%, ma_200 0.8%.
   - Label coverage on test rows: fwd_20 98.9%.
2. **Spot-checks.**
   - For RELIANCE (2019-07-01) and UNITECH (2017-03-01), the rank inputs rebuilt by hand reproduce the stored LightGBM and ridge scores exactly.
   - On 2019-07-01, scipy `spearmanr` equals the pipeline IC (0.357003).
   - fwd_20 and four features recomputed from raw prices for RELIANCE, UNITECH and TATASTEEL match.
3. **Leakage.**
   - **Windows:** the train/validation/test table is in `walkforward_windows.csv`. Example, test year 2019: training labels end 2018-06-25, validation runs 2018-06-26 to 2018-11-29 with labels ending 2018-12-31, and testing starts 2019.
   - **Assertions:** they hold on all 24 splits. The purge holds, no row appears in two blocks, and each row is scored once by its own year's model.
   - **Shuffled-label placebo:** IC 0.006 [−0.013, 0.026].
   - **Score one session late:** IC 0.0709 (base 0.0718).
   - **Non-overlapping days:** t = 4.9 (LightGBM), 4.1 (ridge).
   - **Without extreme or post-last-trade labels:** 0.0737 / 0.0764.
   - **Refit:** identical.
4. **Universe.** UNITECH left the index on 2018-09-28 and traded 1,300 more sessions. Its last score is dated 2018-09-27; it has none after.

## Surprises and incidental observations

- **The 2021 LightGBM 20d model is one tree.** Every model scored negative IC on the 6-month validation block (H2 2020), so early stopping kept almost nothing. Early stopping on a short block reacts to that block's market regime.
- **The ridge alpha grid is inert** at this sample size.
- **The 60d models are negative in 2020.**
- **Ridge beat LightGBM by 0.044 in 2018.**
- **The 5d purge gap (6 sessions) is below the protocol's stated 20.** The 5d labels still don't overlap, so this isn't leakage. It is recorded as a deviation in the protocol.

## Open questions

1. Is the ~0.01–0.02 gain over single factors new information, or a better blend of known ones? (Investigation 2, residual IC.)
2. Would a longer or multi-period validation block make early stopping steadier? Any such change is a new trial.
