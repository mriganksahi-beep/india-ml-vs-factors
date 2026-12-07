# Does machine learning see anything new in Indian stock prices?

*Mrigank Shekhar Sahi · Working paper, December 2026 · [research protocol](docs/RESEARCH_PROTOCOL.md) · [frozen holdout specification](docs/FROZEN_SPEC.md) · [data note](docs/DATA.md)*

## Abstract

This paper asks whether a machine-learning model, given only the prices and trading volumes of the stocks in India's Nifty 500 index, finds information about future returns that simple, well-known factors miss, and whether that information is large enough to trade after Indian costs.

The models do predict returns, but what they predict is mostly already known. A gradient-boosted tree model (LightGBM) and a plain linear model rank stocks' returns over the following month equally well. Most of that ranking is accounted for by four classic factors, and almost all of the rest by other familiar features of the price history. What remains is concentrated in the least liquid stocks, where trading is most expensive.

After realistic Indian costs, no strategy built on the models beats an equal-weight portfolio of the index by a margin that can be distinguished from chance. Nor do the models beat the oldest of the classic factors, twelve-month momentum, which trades less than half as often. Once the number of configurations tried is taken into account, none of the tradable results is significant.

These results come from 2016 to 2023. The years 2024 to 2026 have been withheld, and the test to be run on them has been [fixed in advance](docs/FROZEN_SPEC.md).

![Figure 1](results/figures/hero.png)
*Figure 1. Left: the LightGBM model's predictive power, measured as the average daily rank correlation (IC) between its score and the next 20-day return, as progressively more known information is removed from it. Right: the annual return of the top 10% of stocks by each signal, above an equal-weight portfolio of the whole index, before and after costs. The lines show 95% confidence intervals.*

## 1. The question

Machine learning is now routinely applied to stock selection, and it is easy to build a model that appears to predict returns. The harder questions are whether the model has found anything that a simpler method would not, and whether what it has found survives the cost of trading on it.

India is a useful place to ask these questions. Its market is large and liquid at the top, but costs are high: the securities transaction tax alone is 0.1% of the value of every purchase and sale, and below the largest companies the cost of trading rises quickly. A signal that looks attractive before costs can disappear after them.

The paper therefore asks two questions in turn.
- **Information.** Does a machine-learning model find information in prices and volumes that the well-known factors (momentum, short-term reversal, low volatility and illiquidity) do not already contain?
- **Value.** If it does, is that information large enough to trade on profitably after Indian costs?

A clear negative answer to either question is a valid result, and is reported as one.

## 2. Approach

The models and tests are described in full in [Appendix A](#appendix-a-methodology). In outline:
- **Universe.** Each day, the stocks in the Nifty 500 on that day, so that companies later dropped, merged or delisted are included while they were members. Membership is rebuilt from the index provider's press releases and checked against 19 archived official lists, with which it agrees on 99.86% of names.
- **Inputs.** Ten features computed from prices and volumes alone, including twelve-month momentum, one-month reversal, volatility, illiquidity, trading value, distance from the 52-week high and position relative to the 200-day average.
- **Models.** LightGBM, a flexible model that can capture curved effects and interactions, and ridge regression, a linear model, both trained on the same features. Each year is predicted by a model trained only on earlier years.
- **Measurement.** Each day, stocks are ranked by the model's score and by their return over the following 20 trading days, and the two rankings are correlated. The average of this daily correlation, known as the information coefficient (IC), measures predictive power: zero means none, and values of 0.05 to 0.10 are typical of useful signals.

Every test followed the same procedure, designed to prevent the results from being shaped after the fact.
1. **The design was written down before any model was run**: the universe, the periods, the horizon, the measure of success, the cost model and the six investigations. The [protocol](docs/RESEARCH_PROTOCOL.md) is committed to this repository with its date.
2. **The models were developed on 2014 to 2023**, with predictions evaluated from 2016. The years 2024 to 2026 are sealed in code and will be opened once, for a test [fixed in advance](docs/FROZEN_SPEC.md).
3. **No decision uses information that was not available at the time.** A score computed from the close of one day is traded at the close of the next, and the return is measured from there.
4. **Uncertainty is measured with related observations kept together.** Confidence intervals resample blocks of 60 consecutive trading days, because returns over overlapping 20-day windows are related, and treating them as independent would overstate the strength of the evidence.
5. **Every configuration evaluated is logged**, so that the number of attempts can be counted when judging the best of them.
6. **Every result is reported, whether or not it supported the hypothesis.**

All the data are public and come from the National Stock Exchange (NSE) and NSE Indices. The repository contains the code that downloads and adjusts them.

## 3. The models predict, but mostly what is already known

Both models predict the ranking of returns over the following month, and they do so equally well.
- **LightGBM.** An IC of 0.072, with a 95% confidence interval of 0.045 to 0.098, over 1,959 trading days from 2016 to 2023.
- **Ridge.** An IC of 0.074 (0.043 to 0.105).
- **The difference.** −0.002 (−0.012 to 0.007). The flexible model's capacity for curved effects and interactions adds nothing that can be detected.
- **Checks.** A model given randomly shuffled scores showed no predictive power, and an independent review of the code found no error that would inflate these numbers.

The more important question is how much of this is new. Momentum alone, the tendency of stocks that have risen over the past year to keep rising, has an IC of 0.061 on the same days. To measure what the model adds, its score was stripped each day of everything that known factors could explain, and the remainder was tested for predictive power (Figure 1, left).
- **After the four classic factors** are removed, LightGBM retains an IC of 0.037 (0.024 to 0.049). This is real, and it is positive in every year from 2016 to 2023.
- **After three further familiar features** (distance from the 52-week high, the 200-day trend and a preference for lottery-like stocks), it falls to 0.031.
- **After all ten of the model's own inputs**, with curved relationships allowed, it falls to 0.016 (0.010 to 0.023).

This last figure must be read against the test's own floor. Ridge is by construction a straight-line combination of its inputs, so stripping those inputs from it should leave nothing; in practice the procedure leaves 0.012. LightGBM's 0.016 cannot be distinguished from this floor.

The model's extra predictive power, in other words, is the familiar features of the price history combined well. That has value, but it is not new information.

## 4. Where the extra lies

The models' advantage over the simple factors is not spread evenly across the market.
- **By liquidity.** Splitting each day's universe into thirds by trading value, LightGBM's IC is 0.088 in the least liquid third, 0.081 in the middle and 0.047 in the most liquid. In the most liquid third, the models do no better than a simple blend of the classic factors (Figure 2).
- **By horizon.** Predictive power rises with the horizon. The 20-day score predicts returns over the following 60 days with an IC of 0.10, which suggests the models capture slow-moving tendencies rather than short-term patterns.
- **By year.** IC is positive in all eight years, but 2018 and 2019, when India's small and mid-sized companies fell sharply, account for about a third of it (Figure 3). In 2020 it cannot be distinguished from zero.

![Figure 2](results/figures/liquidity.png)
*Figure 2. Predictive power by liquidity, with each day's universe split into thirds by 60-day trading value. The models' advantage over a blend of classic factors is confined to the less liquid two-thirds.*

The models' advantage therefore lies where it is hardest to collect: in less liquid stocks, which are the most expensive to trade.

## 5. What survives costs

To test whether the predictions can be traded, each signal was turned into a portfolio. Every 20 trading days, the top 10% of the index by score is bought in equal amounts, and its return is compared with an equal-weight portfolio of the whole index. Costs are charged on every trade: the transaction tax, exchange and regulatory charges, brokerage and an estimate of the price impact that rises as liquidity falls, about 0.18% to 0.53% of the value traded on each side.

| Signal | Above the index, before costs | After costs (95% interval) | Share of the portfolio replaced each time | Cost per trade at which the gain disappears |
|---|---|---|---|---|
| LightGBM | 9.5% a year | 3.3% (−2.5 to 9.1) | 68% | 0.56% |
| Ridge | 7.6% | 3.4% (−3.6 to 10.6) | 49% | 0.62% |
| Momentum | 8.2% | **6.1%** (−1.4 to 13.7) | 29% | **1.12%** |
| Blend of classic factors | 5.8% | −1.4% (−6.2 to 3.1) | 65% | 0.36% |

- **No signal beats the index by a margin that rules out chance.** Every interval includes zero, and at twice the assumed costs only momentum remains positive.
- **Costs remove the models' lead over momentum.** Before costs, LightGBM earns the most. But it replaces about two-thirds of its holdings at each rebalance, against under a third for momentum, so its gain is exhausted at about half the cost per trade.
- **Much of the apparent edge cannot be traded.** A portfolio that buys the top 10% and sells short the bottom 10% earns 26% a year before costs. Most of that spread comes from the bottom 10%, and short selling of shares in Indian cash markets is not practical. The part of the edge an Indian investor can collect is about a third of the long–short figure.
- **What the models' top picks do offer is shallower losses.** Their worst fall was 25% to 31%, against 53% for the index. This reflects their tilt towards less volatile stocks rather than skill in picking winners.
- **Among the most liquid stocks**, where costs are lowest, the models beat the index by 0.5% to 1.3% a year after costs.

## 6. Stability, and the number of attempts

Any search over many configurations will produce some that look good by chance, and the best of them looks better the more are tried. The deflated Sharpe ratio, due to Bailey and López de Prado, corrects for this. It estimates the probability that a strategy's true risk-adjusted return exceeds what the best of the attempts would have shown by luck alone. A value of 0.95 is the conventional threshold.

The trial log records 168 evaluations, of which 53 were judged genuinely distinct configurations that could have been chosen as the final strategy (the [classification](results/stability/trial_classification.csv) is published). With 53 attempts, the best of a set of worthless strategies would be expected to show an annual Sharpe ratio of about 0.83.

| Strategy (after costs) | Annual Sharpe ratio | Deflated Sharpe ratio |
|---|---|---|
| LightGBM, top 10% above the index | 0.40 | 0.13 |
| Ridge, top 10% above the index | 0.33 | 0.09 |
| Momentum, top 10% above the index | 0.60 | 0.27 |
| LightGBM, top 10% held outright | 1.00 | 0.64 |

None reaches the threshold. The last row is the highest because holding stocks outright also earns the market's return; it measures exposure to Indian equities more than skill. The conclusion does not depend on how the attempts are counted: between 35 and 157 trials, the highest deflated Sharpe ratio among the strategies measured against the index is 0.45.

![Figure 3](results/figures/by_year.png)
*Figure 3. Left: predictive power by year for LightGBM and momentum, with 95% confidence intervals. Right: the return of each signal's top 10% above the index after costs, by year. The shaded years, 2018 and 2019, carry much of the models' advantage.*

Three further checks were run directly against momentum.
- **Head to head.** Compared on the same days, LightGBM's IC exceeds momentum's by 0.011 (−0.010 to 0.033), and ridge's by 0.013. Neither difference can be distinguished from zero. After costs, LightGBM's portfolio trails momentum's by 2.8% a year (−11.0 to 4.9), and it trails at every one of the 20 possible starting dates.
- **Without 2018 and 2019.** The models' IC falls to about 0.05, close to momentum's 0.045, and their return above the index after costs falls to about zero. Momentum keeps about 4.5% a year. LightGBM's information beyond the four classic factors, however, barely changes (0.037 to 0.032), so what depends on those two years is the models' advantage over momentum, not that residual information itself.
- **The model's settings.** In 2021 the LightGBM model's stopping rule kept a single decision tree, which produced only about 28 distinct scores a day. Retraining with a validation period twice as long changed the IC by −0.001 (−0.006 to 0.003). The headline result does not depend on this choice.

## 7. Conclusion

Given only prices and volumes, a machine-learning model of Indian stocks predicts returns about as well as a linear model, and both predict them mainly by recombining effects that have long been documented. The small remainder lies in less liquid stocks, and the cost of trading those stocks is enough to remove it. Twelve-month momentum, which trades far less, does as well as the models before costs and better after them, though not by a margin that can be distinguished from chance.

The negative result is the useful one. It suggests that, in this market and with this information, the limiting factor is not the flexibility of the model but the information it is given and the cost of acting on it. Three questions remain open:
- whether the result holds in the withheld years 2024 to 2026, which will be tested once, as [specified in advance](docs/FROZEN_SPEC.md);
- whether information beyond prices and volumes, such as company accounts, ownership changes or corporate events, gives a model something the factors lack;
- whether a rule that trades less, for example by holding a stock until it leaves the top fifth rather than the top tenth, would let the models' small advantage survive costs. Such a rule was not specified in advance, so it would be a new test.

## Appendix A: Methodology

<details>
<summary>How the data were built, how each model was trained and how each figure in the paper was estimated</summary>

**A.1 Data.** Details and checks are in the [data note](docs/DATA.md).
- *Prices and volumes.* NSE's daily equity bhavcopy files, 2010 to 2026, which list every traded stock, including those later delisted or merged.
- *Adjustment.* Splits, bonuses and consolidations from NSE's corporate-action files, each confirmed against the price move on the ex-date, plus a short [hand-checked file](data/reference/corporate_actions_manual.csv) in which every row cites a public source. Demergers are neutralised. Returns are price returns: ordinary cash dividends are not added back.
- *Membership.* Rebuilt from NSE Indices press releases (each event linked to its PDF in [`nifty500_events.csv`](data/reference/nifty500_events.csv)), reconciled against 19 archived official lists (99.86% agreement). Scheduled changes postponed during the 2020 lockdown are resolved to the later date.
- *Renames.* NSE's symbol-change file, plus renames detected from unchanged ISINs.
- *A real gap.* Six stocks traded on NSE only under its "Permitted to Trade" category, which NSE withdrew on 26 October 2023. They have no NSE prices until April 2026. The one that was in the index left it on the same day.

**A.2 Universe and periods.**
- *Universe.* Each day's Nifty 500 members with a price that day: 883 companies over 2014 to 2023, about 500 on any day.
- *Development.* Signal dates 1 January 2014 to 29 December 2023. Labels that would end after 29 December 2023 are removed, so no return from 2024 is used.
- *Withheld.* Signal dates from 1 January 2024. The panel can be loaded only by a call that declares the run final.

**A.3 Features.** Computed from data up to each day's close: twelve-month momentum excluding the last month (`mom_12_1`), one-month and one-week reversal, 60-day volatility, the largest daily return in the past month, 60-day Amihud illiquidity, 60-day average trading value and its trend, distance from the 52-week high, and position relative to the 200-day moving average. Infinite values are set to missing and reported.

**A.4 Labels.** The return from the close of the day after the signal to the close 20 trading sessions later (5 and 60 sessions are secondary). A stock that stops trading is assumed to hold cash at its last price.

**A.5 Models (section 3).**
- *Walk-forward.* Each test year from 2016 to 2023 is predicted by a model trained on all earlier years.
- *Validation and purge.* Early stopping and the ridge penalty use the last 126 sessions before the test year. Training labels end before the validation period starts, and validation labels end before the test year starts (a gap of 21 sessions at the 20-day horizon).
- *Inputs.* The ten features, converted to ranks within each day.
- *LightGBM.* Fixed parameters set before any results were seen, up to 2,000 trees, stopping after 100 without improvement.
- *Ridge.* Penalty chosen from 0.1 to 1,000 on the validation period.

**A.6 IC and its uncertainty.** The daily Spearman rank correlation between score and label, over days with at least 100 stocks. The mean is reported with a 95% interval from a circular block bootstrap: 2,000 resamples of 60-day blocks, with a fixed seed. Differences between signals are computed day by day on identical days.

**A.7 Information beyond the factors (section 3, Figure 1 left).** Each day, the score is regressed across stocks on the known factors (ranked, with missing values set to the median rank), and the IC of the residual is measured. The four classic factors are momentum, one-month reversal, low volatility and illiquidity. The extended set adds the 52-week high, the 200-day trend and the largest daily return. The final set uses all ten inputs with squared and cubic terms. The floor is the residual IC of ridge against its own ten inputs (0.012).

**A.8 Portfolios (section 5, Figure 1 right).**
- *Construction.* Every 20 sessions from the first session of 2016, the universe is sorted into tenths by score, and each tenth is held in equal weights. Ties are broken by stock identifier. All 20 possible starting dates are also reported.
- *Benchmark.* An equal-weight portfolio of the whole universe, charged no costs.
- *Turnover.* Half the sum of absolute changes in weight, after the previous holdings have drifted with returns.
- *Costs.* Per side: securities transaction tax 0.1%, exchange, regulatory and stamp charges 0.02%, brokerage 0.01%, and impact of 0.05%, 0.15% or 0.40% by the stock's liquidity third on the trade date. Results are also shown at half and double these costs.
- *Statistics.* Annualised as the mean 20-day return times 12.6. Intervals resample blocks of 6 periods.

**A.9 Deflated Sharpe ratio (section 6).** Following Bailey and López de Prado (2014). The expected maximum Sharpe ratio of N trials uses the variance of the Sharpe ratios of the 16 independent portfolio configurations. The probability that the observed Sharpe ratio exceeds it allows for the skewness and fat tails of the 98 period returns. The implementation reproduces the paper's published worked example as a test.

**A.10 Validation.** Every result in [`results/`](results/) is accompanied, in its report, by the coverage of its data, a recomputation of two or three stock-days by hand, an explicit check that no future information was used, and a check, with a named stock, that the universe was applied as of each date. A separate review tried to break the pipeline and found no error that would inflate the results ([red-team report](results/redteam/REPORT.md)).
</details>

## Appendix B: Repository and reproduction

<details>
<summary>Repository map and commands</summary>

| Path | Contents |
| --- | --- |
| `src/imvf/data/` | Download, adjustment, symbol changes, membership |
| `src/imvf/research/` | Panel, features, labels, models, metrics, portfolios, deflated Sharpe ratio |
| `scripts/` | One script per step, from downloading the data to drawing the figures |
| `data/reference/` | Membership events with sources, manual corporate actions, symbol changes |
| `docs/RESEARCH_PROTOCOL.md` | The design, written before any model was run |
| `docs/FROZEN_SPEC.md` | The single test to be run on 2024–2026 |
| `results/*/REPORT.md` | One report per investigation, with its validation |
| `results/trial_log.csv` | Every configuration evaluated |
| `tests/` | Unit tests, including checks that no feature or label uses future data |

| Report | Question |
| --- | --- |
| [Baselines](results/baselines/REPORT.md) | How well do the classic factors predict? |
| [Models](results/models/REPORT.md) | How well do LightGBM and ridge predict, and do they differ? |
| [Incremental value](results/incremental/REPORT.md) | What do the models know beyond the factors, and where? |
| [Tradability](results/portfolios/REPORT.md) | Does any of it survive Indian costs? |
| [Stability](results/stability/REPORT.md) | Is it stable over time, and significant given the attempts made? |
| [Robustness](results/robustness/REPORT.md) | Models against momentum, without 2018–19, and with other settings |
| [Red team](results/redteam/REPORT.md) | An attempt to find errors that would inflate the results |

```bash
pip install -r requirements.txt && pip install -e .
make test        # unit and point-in-time tests (no data needed)
make data        # downloads NSE files, builds the adjusted prices and the membership table
python scripts/build_research_panel.py
python scripts/run_baselines.py && python scripts/run_models.py
python scripts/run_incremental.py && python scripts/run_portfolios.py
python scripts/run_stability.py && python scripts/run_robustness.py
python scripts/make_figures.py
```

`notebooks/run_all.ipynb` runs the download steps in Google Colab and stores the raw files as small parquet chunks, so the rest of the pipeline runs anywhere in minutes.
</details>

## Declaration of AI use

This project used Claude, an AI assistant made by Anthropic, to write most of the code, run the analyses and draft the text, under the author's direction. The author chose the research question, fixed the design before any model was run, decided which lines of inquiry to pursue, and reviewed the results and the text. The author takes full responsibility for the content.

## About

This is an independent research project by Mrigank Shekhar Sahi, an equity research associate based in Delhi NCR. It was carried out in his own time using public data from the National Stock Exchange of India and NSE Indices. Comments, corrections and questions are welcome through the repository's issues.

The code and reports are released under the [MIT License](LICENSE), and nothing here is investment advice.
