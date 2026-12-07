# Red-team audit of the research pipeline (development period)

An independent reviewer, who wrote none of the code, tried to break the headline: walk-forward out-of-sample 20d IC of LightGBM 0.072 and ridge 0.074 (2016–2023), momentum 0.060. The scripts and evidence are in this folder (`rt_*.py`, `findings.csv`, `*_checks.json`); `tests/test_redteam.py` keeps four executable checks.

## Verdict

**No bug found that inflates the headline.** All three ICs reproduce exactly from the stored scores using an independent Spearman implementation.

## Issues found (all low severity; none moves the IC)

1. **The baseline quote used a different period.** Momentum's 0.060 is over 2014–23; the models cover 2016–23. On the models' own days momentum is 0.0606. **Fix:** quote baselines on the same days (done in the write-up).
2. **Two years carry a large share of the mean.** Ridge's IC is 0.163 in 2018 and 0.145 in 2019, against 0.03–0.07 in other years, and low volatility alone does 0.137 / 0.110 in those years. This is not a data artefact: it survives removing stale and cash-rule label windows. **Fix:** also report the mean without 2018–19.
3. **Two stocks have a 2½-year price gap.** KIRLFER and KENNAMET have no NSE price rows from 2023-10-26 to 2026-04-19. The gap is in the raw bhavcopy parse (same ISIN before and after), so it is a data issue; KIRLFER has 17 development-panel rows with stale-filled labels. **Fix:** check those dates' raw files for the series these stocks traded in (open), and flag labels spanning a trading gap of more than 60 sessions.
4. **Unlogged debug runs.** Runs made with `--no-log` leave no row, so the trial count behind the deflated Sharpe can't be fully audited.

## Checks passed (what and how)

| check | how | result |
|---|---|---|
| Labels | 300 random stock-days (seed 12345), recomputed independently at 5/20/60d | 0 mismatches; the purge at 2023-12-29 is exact |
| Features | all 10 recomputed independently on the same 300 rows | 0 mismatches; pre-membership rows feed history, and no non-member row is in the panel |
| Membership mask | 20 random (stock, date) pairs + 3 boundary cases against the spells file; a full join | all match; 0 mismatched rows |
| Daily ranks | rebuilt from each day's rows alone, on 16 full days | reproduce the stored scores (ridge to 3e-16, LightGBM exact); the target is never an input; the 0.5 fill carries no label information |
| Walk-forward | all 24 splits rebuilt on the market calendar | purge gaps exact; early stopping uses validation only; the ridge alpha choice reproduces |
| Adjusted prices | adj_close[t]/adj_close[t−1] − 1 = ret[t] on all 7.39M rows (max error 2.2e-6) | later splits cancel from every feature and label; dropping the 4,053 test rows with any adjustment in the label window gives IC 0.0721 / 0.0738 |
| Survivorship | 2015-06-30 members compared with today's list | 252 of 500 are not in today's list; delisted names (ALBK, AMTEKAUTO, ABGSHIP) are present before they left |
| Placebo | fwd_20 shuffled within each day, 20 times | \|IC\| ≤ 0.0028 for LightGBM, ridge and momentum |
| Duplicates | prices, panel and scores | none; no rename counted twice on a day; 499–501 names every day |

## Residual risks not ruled out

- **Membership:** whether the reconstructed membership is historically exact. It matches the official lists 99.86%.
- **Corporate actions:** whether NSE's corporate-action factors are correct event by event.
- **Unlogged runs:** tuning done in unlogged runs.
- **Returns:** price-only returns.
