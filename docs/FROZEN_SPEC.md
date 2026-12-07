# Frozen specification for the single holdout run

Frozen on 7 December 2026, after all development work (investigations 1–7) and before the holdout was opened.
Nothing below may change once the holdout run starts. The run happens once; its numbers are reported whatever they are.

## What is tested

The development results, restated as claims the holdout can confirm or reject:

| # | Development finding (2016–2023) | Holdout test |
|---|---|---|
| H1 | LightGBM 20d IC 0.072 [0.045, 0.098] | Mean daily 20d IC of `lgbm_20` > 0, 95% CI lower bound > 0 |
| H2 | Ridge ≈ LightGBM (difference −0.002) | IC(lgbm_20) − IC(ridge_20), same days: CI includes 0 |
| H3 | Models ≈ momentum alone (lgbm − mom +0.011, CI includes 0) | IC(lgbm_20) − IC(mom_12_1), same days: CI includes 0 |
| H4 | Residual IC over the 4 baselines 0.037; method floor ~0.012 | Residual IC of `lgbm_20` vs the 4 baselines; reported against the same floor |
| H5 | Net long-only top decile minus universe: lgbm 3.3% [−2.5, 9.1], momentum 6.1% | Same construction; CI includes 0 for lgbm |
| H6 | Edge concentrated in the least liquid tercile | IC by liquidity tercile |

H2, H3 and H5 are pre-registered **nulls**: the development evidence predicts no significant difference. A significant result in the opposite direction would be reported as a contradiction of the development findings.

## Data and universe

- Signal dates 2024-01-01 to the last date whose 20d label ends inside the data (`load_research_panel("holdout", final_run=True)`).
- Universe: Nifty 500 members as of each day (`data/reference/nifty500_membership.csv`).
- Labels, entry lag, cash rule for stocks that stop trading: exactly as in `docs/RESEARCH_PROTOCOL.md`.

## Models (frozen)

- **One model of each kind, trained on development data only** — no retraining inside the holdout, so no holdout label ever reaches a model.
- Training rows: signal dates 2014-01-01 up to the purge before the validation block. Validation: the last 126 sessions of the development period, purged by h+1 = 21 sessions on both sides, so every validation label ends by 2023-12-29.
- Features: the 10 in `imvf.research.features.FEATURES`, cross-sectional ranks, as in `scripts/run_models.py`.
- LightGBM: `models.LGBM_PARAMS`, up to 2,000 rounds, early stopping after 100 (validation block above).
- Ridge: alpha chosen from `models.RIDGE_ALPHAS` on the validation block by IC.
- The 252-session validation block and the fixed-22-round variant (investigation 7) are **not** used: they did not change IC and were not pre-specified.

## Baselines (frozen)

- Momentum = `mom_12_1`; the blend = the equal-weight rank blend of the 4 signed baselines in `features.BASELINES`, as in `scripts/run_baselines.py`.

## Metrics (frozen)

- **IC:** daily Spearman IC (`metrics.daily_ic`, at least 100 names), mean with circular block-bootstrap 95% CI (block 60, 2,000 resamples, seed 20261207). Differences are computed day by day on identical days.
- **Residual IC:** `incremental.residualize_daily` against the 4 baselines, as in investigation 2.
- **Portfolios:** `portfolios.py` exactly as in investigation 5: 10 deciles, equal weight, rebalance every 20 sessions from the first 2024 session (offset 0 is the headline; all 20 offsets reported), ties broken by stock_id (`rank(method="first")`), costs from `costs.cost_per_side` (half / base / double), benchmark = equal-weight universe with no costs, block bootstrap of 6 periods.
- **Liquidity:** terciles of 60-day traded value, defined each day (`liq_bucket` in the panel).

## Known limits stated before the run

- **Power is low.** About 2.8 years of signal dates (~700 IC days, ~35 portfolio periods). A true IC of 0.05 may not clear zero; a portfolio CI will be roughly twice as wide as in development.
- The holdout period is one market regime (2024–26), so a single result cannot settle stability.
- No deflated Sharpe is computed for the holdout: it is one pre-specified run (N = 1 by construction).

## Pre-run data checks (done before opening, recorded in the holdout report)

1. **Resolved before freezing.** Six stocks (GOODYEAR, GRAUWEIL, KENNAMET, KIRLFER, KOVAI, NOVARTIND) have no NSE rows 2023-10-26 → 2026-04-19. This is real, not a cache gap: NSE withdrew dealings in "Permitted to Trade" securities from 26 Oct 2023 (circular NSE/CML/58560, 25 Sep 2023), and NSE Indices removed KIRLFER from the Nifty 500 on the same date (press release of 17 Oct 2023), which the membership file already records (spell ends 2023-10-26). None of the six is a member during the holdout, so it is unaffected. A dev-period label spanning the stop is treated by the cash rule, as for any stock that stops trading on NSE.
2. Flag every holdout label that spans a trading gap of more than 60 sessions for its stock, and report results with and without them.

## Afterwards

The holdout report goes to `results/holdout/REPORT.md` and the overall conclusions to `docs/FINDINGS.md`. Any analysis invented after seeing the holdout is labelled exploratory.
