# Investigation 6: stability by year and deflated Sharpe ratio

Development period only (2016–2023 out-of-sample). The holdout was not loaded.
Code: `src/imvf/research/stability.py`, `scripts/run_stability.py`, `tests/test_stability.py`. Tables: CSVs in this folder.

## Scope

- Daily 20d IC from `ic_daily_models.parquet` / `ic_daily_baselines.parquet`, restricted to 2016–2023 (1,959 common days; the 492 baseline-only 2014–15 days are excluded and counted).
- Period returns from `results/portfolios/period_returns.csv` (all_universe, offset 0, 98 periods). Trial log: 137 rows at the time of the run.
- Per-year IC CIs: circular block bootstrap, block 20, 2,000 resamples, seed 20261207. Half-split difference: block 60, each half bootstrapped separately.

## Findings (numbers only)

### 20d IC by year, mean [95% CI]

| year | days | lgbm_20 | ridge_20 | momentum | blend |
|---|---|---|---|---|---|
| 2016 | 247 | 0.042 [−0.017, 0.102] | 0.043 [−0.029, 0.118] | 0.022 [−0.034, 0.074] | 0.026 [−0.010, 0.061] |
| 2017 | 248 | 0.056 [0.012, 0.099] | 0.049 [−0.002, 0.101] | 0.076 [0.030, 0.123] | 0.062 [0.031, 0.092] |
| 2018 | 246 | 0.119 [0.055, 0.179] | 0.163 [0.083, 0.237] | 0.081 [0.026, 0.135] | 0.040 [0.003, 0.081] |
| 2019 | 245 | 0.142 [0.053, 0.217] | 0.145 [0.041, 0.233] | 0.134 [0.037, 0.220] | 0.102 [0.048, 0.155] |
| 2020 | 252 | 0.040 [−0.068, 0.144] | 0.028 [−0.099, 0.153] | −0.001 [−0.124, 0.116] | 0.038 [−0.017, 0.099] |
| 2021 | 248 | 0.059 [0.013, 0.105] | 0.052 [−0.009, 0.116] | 0.085 [0.030, 0.139] | 0.069 [0.029, 0.107] |
| 2022 | 248 | 0.073 [0.033, 0.112] | 0.074 [0.029, 0.116] | 0.014 [−0.037, 0.069] | 0.023 [−0.022, 0.067] |
| 2023 | 225 | 0.042 [−0.004, 0.095] | 0.035 [−0.009, 0.086] | 0.077 [0.046, 0.112] | 0.022 [−0.019, 0.053] |
| all | 1,959 | 0.0718 [0.045, 0.098] | 0.0737 [0.043, 0.105] | 0.0606 [0.032, 0.089] | 0.0478 [0.029, 0.067] |

### Long-only top decile minus universe, net base: sum per year / annualised Sharpe of that year's periods

| year | periods | lgbm_20 | ridge_20 | momentum | blend |
|---|---|---|---|---|---|
| 2016 | 13 | +7.0% / 0.90 | +2.9% / 0.32 | −9.2% / −1.02 | −3.7% / −0.78 |
| 2017 | 12 | −4.6% / −1.08 | −1.9% / −0.45 | +22.9% / 3.05 | −5.3% / −1.19 |
| 2018 | 13 | +10.3% / 2.11 | +22.3% / 2.78 | +5.5% / 0.67 | −0.8% / −0.16 |
| 2019 | 12 | +12.1% / 1.47 | +10.3% / 1.06 | +15.8% / 1.78 | +6.4% / 1.40 |
| 2020 | 12 | −4.3% / −0.28 | −8.6% / −0.43 | −3.3% / −0.25 | −7.8% / −0.91 |
| 2021 | 13 | +0.5% / 0.08 | +0.5% / 0.07 | +11.1% / 1.07 | +3.3% / 0.48 |
| 2022 | 12 | +5.4% / 1.00 | +6.2% / 1.08 | −6.8% / −0.73 | −2.1% / −0.44 |
| 2023 | 11 | −0.8% / −0.21 | −4.9% / −0.85 | +11.3% / 1.74 | −0.8% / −0.22 |

Per-year sums match `results/portfolios/by_year.csv` to 2e-6. Per-year Sharpes rest on 11–13 observations.

### Counts and which years drive the result

| | IC > 0 (years) | IC CI above 0 | net excess > 0 | total net excess | best year | total without best year | 2018+2019 |
|---|---|---|---|---|---|---|---|
| lgbm_20 | 8/8 | 5 | 5/8 | +25.6% | 2019 (+12.1) | +13.5% | +22.4% |
| ridge_20 | 8/8 | 3 | 5/8 | +26.8% | 2018 (+22.3) | +4.5% | +32.6% |
| momentum | 7/8 | 5 | 5/8 | +47.3% | 2017 (+22.9) | +24.4% | +21.3% |
| blend | 8/8 | 4 | 2/8 | −10.8% | 2019 (+6.4) | −17.2% | +5.6% |

Mean IC with the most influential year removed: lgbm without 2019 0.0618; ridge without 2018 0.0609; momentum without 2019 0.0501; blend without 2019 0.0400.

### First half vs second half: mean IC 2016–19 minus 2020–23

| | 2016–19 (986 d) | 2020–23 (973 d) | difference [95% CI] |
|---|---|---|---|
| lgbm_20 | 0.0894 | 0.0539 | +0.036 [−0.013, +0.086] |
| ridge_20 | 0.0996 | 0.0475 | +0.052 [−0.005, +0.113] |
| momentum | 0.0781 | 0.0428 | +0.035 [−0.020, +0.091] |
| blend | 0.0574 | 0.0381 | +0.019 [−0.011, +0.051] |

### Trial accounting (`trial_classification.csv`)

| investigation | independent | dependent |
|---|---|---|
| 2_baselines | 31 | 14 |
| 1_3_models | 4 | 3 |
| 2_4_incremental | 0 | 55 |
| 5_portfolios | 16 | 14 |

- **N_independent = 51:** 16 signal × portfolio-type rows; 13 pre-specified baseline signal × horizon rows (momentum and blend at 20d counted via their portfolios); 18 single-feature diagnostics (6 non-baseline features × 3 horizons, counted because their dev ICs were seen and could have been picked); 4 model rows at 5d and 60d.
- **Dependent:** placebos, duplicate diagnostics, all residual-IC / control / difference / subset / horizon / decay rows, terminal-value / tie-break / offset re-runs.
- **Lower N = 33** (single-feature diagnostics treated as dependent). **Conservative N = 135** (every row except the 2 placebos).

### Deflated Sharpe ratio (net base costs, 98 periods, per-period units)

- Cross-trial variance V = sample variance of the 16 independent portfolio Sharpes (per period, annual / √12.6): V = 0.010412. Sensitivity V_excess12 = 0.007317 (excludes the 4 long-only absolute Sharpes).
- Expected max Sharpe SR0 = 0.2330 per period (0.83 annualised) at N = 51; 0.2688 (0.95) at N = 135.

| strategy | SR/period (ann.) | skew | kurt | PSR vs 0 | **DSR N=51** | N=135 | N=33 | N=51, V_excess12 |
|---|---|---|---|---|---|---|---|---|
| lgbm top − universe | 0.1132 (0.40) | −0.72 | 6.28 | 0.856 | **0.130** | 0.072 | 0.168 | 0.220 |
| ridge top − universe | 0.0931 (0.33) | −1.13 | 8.62 | 0.807 | **0.096** | 0.051 | 0.127 | 0.171 |
| momentum top − universe | 0.1691 (0.60) | −0.27 | 3.79 | 0.947 | **0.271** | 0.171 | 0.329 | 0.401 |
| lgbm long-only absolute | 0.2809 (1.00) | −1.79 | 10.08 | 0.984 | **0.642** | 0.537 | 0.690 | 0.742 |
| lgbm long-short (theoretical) | 0.2229 (0.79) | −0.13 | 4.63 | 0.983 | **0.461** | 0.331 | 0.528 | 0.603 |

## Interpretation (kept separate)

- **Consistent in direction, not in strength.** Model IC is positive in all 8 years, but 2018–19 carry about a third of the mean, 2020 is indistinguishable from zero, and every signal is weaker in 2020–23. The half-split CIs include zero, so "decay" is suggestive, not shown.
- **Tradable excess is concentrated.** Ridge's net excess is essentially 2018 (without it, +4.5% over seven years). LightGBM keeps about half without 2019. Momentum's excess is the most evenly spread, despite having the least stable IC.
- **After deflation, no top-minus-universe strategy is significant.** ML DSRs are 0.10–0.13; momentum is highest at 0.27. With these trials, a Sharpe of about 0.83 is what the best of 51 null strategies would be expected to show.
- **The long-only absolute DSR (0.64) mainly measures equity beta and low volatility**, and is still below 0.95.
- **Robust to the trial count:** across N = 33–135 and both V choices, the largest top-minus-universe DSR is 0.40.

## Validation, shown not claimed

1. **Coverage.** 1,959 IC days for every signal, 0 NaN, identical day sets (asserted). 245–252 days a year; 2023 has 225 because of the boundary purge. 11–13 portfolio periods a year, 98 in total, 0 NaN; stored net series checked against `top_gross − cost − bench`.
2. **Spot-check, IC.** lgbm_20's 2019 daily IC recomputed from `scores_dev` and `panel_dev` with `scipy.stats.spearmanr`: mean 0.1415676393 over 245 days, equal to the pipeline; largest daily difference 1.1e-16; 0 of 122,561 rows missing a label.
3. **Spot-check, DSR (lgbm top − universe) in plain numpy:** T = 98, mean 0.002616, sd 0.023116, SR 0.113165, skew −0.7230, kurt 6.2799; Z(51) = 2.28388; SR0 = √0.010412 × 2.28388 = 0.23304; denominator 1.04820; z = −1.1264; DSR = 0.1300, identical to the module. The DSR function reproduces the Bailey & López de Prado (2014) worked example (DSR 0.9004) as a unit test.
4. **Leakage.** Only already out-of-sample scores and dev labels. Last IC date 2023-11-29, label ends 2023-12-29 (the boundary). Last portfolio period exits 2023-12-04.
5. **Universe.** UNITECH left the index on 2018-09-28; its last score in `scores_dev` is 2018-09-27, with no later rows.

## Surprises and incidental observations

- **The cross-trial variance of Sharpe (0.0104) is almost exactly 1/T = 0.0102**, the null sampling variance with 98 observations: the spread of Sharpes across the 16 strategies is what noise alone produces.
- Ridge's portfolio result is one year (2018 = 83% of its total), and offset 0 is its best start date, so its DSR is if anything too high.
- Momentum has the least stable IC but the most robust net excess: IC stability and tradability don't line up because turnover dominates.
- 2020 IC CIs are about twice as wide as calm years.
- Fat left tails (lgbm long-only kurtosis 10.1, skew −1.79) noticeably cut PSR.

## Update after investigation 7 (robustness)

Investigation 7 added 22 trial-log rows, 2 of them new configurations (`lgbm_20_val252`, `lgbm_20_fixed22`). `run_stability.py` now classifies them, and was re-run: **N_independent = 53** (lower 35, conservative 157). SR0 at N = 53 is 0.2345 per period (0.83 annualised). DSR at N = 53: lgbm top − universe **0.127**, ridge 0.094, momentum 0.266, lgbm long-only absolute 0.638. The largest top-minus-universe DSR across every N and V choice is now 0.45 (momentum, N = 35, V_excess12). The tables above use the original N = 51; `dsr.csv` holds the updated values. No conclusion changes.

## Open questions

1. N for the frozen spec: 51 (recommended) or 33. The conclusion holds either way.
2. PSR assumes independent period returns; autocorrelation was not tested.
3. Trials are correlated (lgbm/ridge scores 0.78), so the effective N is lower than the count; a clustering-based N was not attempted.
4. V rests on only 16 portfolio Sharpes.
