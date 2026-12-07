# Research protocol

## What this repo is for

One question, answered carefully:

> **Does a machine-learning model find information in Indian stock prices and volumes that simple, well-known factors miss, and is that information large enough to trade after costs?**

A reader should come away with three things:
1. a number they can trust (with its uncertainty);
2. a clear view of where any edge lives (liquidity, horizon, period) and whether it survives costs;
3. evidence that the result is not an artefact of look-ahead, survivorship or multiple testing.

The repo does a few things and does them properly. A clean "no" is a valid answer and will be reported as one.

## Fixed design decisions (pre-registered 7 Dec 2026, before any model was run)

| Item | Decision |
|---|---|
| Universe | Nifty 500 members **as of each day** (`data/reference/nifty500_membership.csv`), with a price that day |
| Development period | Signal dates 2014-01-01 to 2023-12-29, with every label ending by 2023-12-29 (labels that would reach into 2024 are purged) |
| Holdout | Signal dates 2024-01-01 to the end of the data. **Sealed.** Only `load_research_panel(period="holdout", final_run=True)` opens it, once, after all development choices are frozen in `docs/FROZEN_SPEC.md` |
| Headline horizon | 20 trading days. 5 and 60 days are reported as secondary |
| Headline metric | Mean daily cross-sectional Spearman IC of the score with the forward return, with a 95% circular block-bootstrap CI (block = 60 sessions, 2,000 resamples, fixed seed) |
| Inputs | Prices and volumes only (the canonical features in `imvf.research.features`). No fundamentals, no sector data |
| Returns | Price returns from adjusted closes, **entered one day after the signal**: a score from the close of day t is traded at the close of t+1, and the h-day label is close t+1 to close t+1+h (market sessions). A stock that stops trading holds cash at its last price (`docs/DATA.md`, limitation 3) |

## The six investigations

1. **Signal.** Out-of-sample IC of the ML model on the development period, walk-forward.
2. **Incremental value.** IC of the five baselines (12-1 momentum, 1-month reversal, low volatility, Amihud illiquidity, their linear blend), and the ML score's IC **after regressing out** the baselines cross-sectionally each day (residual IC).
3. **ML vs linear.** The same features, the same walk-forward, a linear model (ridge on ranks) against LightGBM.
4. **Where.** IC by liquidity bucket (traded value terciles, defined each day) and by horizon (5/20/60).
5. **Tradability.** Decile portfolios and a long-short (top minus bottom decile) at 20-day rebalancing; turnover; returns net of an Indian cost model; the break-even cost.
6. **Stability.** IC and long-short return by calendar year; the deflated Sharpe ratio using the number of configurations tried (from `results/trial_log.csv`).

## Rules for every agent and every result

**Point in time.**
- A score for day t uses data up to the close of day t only.
- Trades happen at the close of day t+1 (a one-day implementation lag), and returns are measured from close t+1 to close t+1+h.
- Membership on day t is the index as it was on day t.

**Walk-forward.**
- Each test year is predicted by a model trained on earlier years only.
- Early stopping and tuning use a validation block that also ends before the test year. Training labels must end before validation starts, and validation labels before the test year (a purge of h+1 sessions).
- Recorded deviation (7 Dec 2026): the protocol first said "a purge gap of 20 sessions". The implemented purge is h+1 sessions (6 / 21 / 61). That is the no-overlap condition, and it is at least 20 for the headline horizon; for 5d it is 6.
- Never tune on the test window.

**Shared code only.**
- Use `imvf.research` for the universe, labels, features and metrics; do not reimplement them.
- If something seems missing or wrong there, stop and report it; do not patch around it.

**No silent drops.**
- Every filter states how many rows it removes.
- Coverage (the share of universe rows with a valid value) is printed for every feature and score used.

**Validation, shown not claimed.** Every result comes with:
- coverage;
- a hand spot-check of two or three stock-days;
- an explicit leakage check;
- a universe check with a named stock;
- a bootstrap CI.

**Trial log.**
- Every configuration evaluated on the development period is appended to `results/trial_log.csv` (one row per run).
- This is what the deflated Sharpe ratio uses, so it must be complete.

**Suspicion.**
- An IC above 0.05 at 20 days, or a long-short Sharpe above 1.5 net of costs, is treated as a probable bug until it survives a targeted check.

**Reporting.**
- Report the number, good or bad.
- Keep "what the code found" separate from "what it might mean".
- Flag anything surprising.

## Cost model (India, cash equities, delivery)

Per side, as a share of traded value:
- securities transaction tax 0.1%;
- exchange, SEBI and stamp charges about 0.02%;
- brokerage 0.01%;
- half-spread and impact by liquidity tercile: 0.05% (top), 0.15% (middle), 0.40% (bottom).

That gives about 0.18% / 0.28% / 0.53% per side by tercile. Results are also shown at 0.5× and 2× these costs, and as the break-even cost per side.

## Repo layout (target)

```
src/imvf/data/        data layer (done; see docs/DATA.md)
src/imvf/research/    panel, labels, features, metrics, models, portfolios
scripts/              one script per step
results/              small CSVs and figures produced by the scripts (committed)
docs/                 DATA.md, RESEARCH_PROTOCOL.md, FROZEN_SPEC.md, FINDINGS.md
tests/                unit tests, including leakage tests in CI
```
