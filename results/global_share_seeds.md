# Global shocks' share of UK variance, seed by seed

Written by `scripts/run_global_share_seeds.py`. Share of the four-quarter-ahead forecast-error variance due to the world demand, energy and supply shocks. Sample 1992Q1-2023Q2, as in `tests/test_validation.py`. The published shares use the sample to 2025Q3 and are in `results/summary.md`.

**Posterior mean** is the share on each accepted draw, averaged. The paper's Figure 4 plots it and the tests use it. **Sum of medians** adds rescaled per-shock medians. It is reported only: the "inside the band" column shows what a test on it would do.

## Pull-request gate: 40,000 draws, no importance weights

192 seeds, 2486 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 37.3% | 0.02 | 0.25 | 36.7% to 38.0% | 30 to 60% | 192 of 192 |
| UK GDP | Sum of medians | 41.6% | 0.04 | 0.51 | 40.5% to 43.2% | 30 to 60% | 192 of 192 |
| UK CPI | Posterior mean | 53.8% | 0.03 | 0.34 | 53.0% to 54.6% | 30 to 60% | 192 of 192 |
| UK CPI | Sum of medians | 62.3% | 0.04 | 0.60 | 60.8% to 63.7% | 30 to 60% | 0 of 192 |

## Nightly check: 20,000 draws, importance weights

192 seeds, 1242 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 34.8% | 0.05 | 0.63 | 33.3% to 36.3% | 33 to 58% | 192 of 192 |
| UK GDP | Sum of medians | 38.5% | 0.09 | 1.19 | 35.2% to 42.1% | 33 to 58% | 192 of 192 |
| UK CPI | Posterior mean | 52.0% | 0.05 | 0.75 | 49.5% to 54.5% | 40 to 60% | 192 of 192 |
| UK CPI | Sum of medians | 59.7% | 0.10 | 1.41 | 55.8% to 63.4% | 40 to 60% | 109 of 192 |

## Many draws: 100,000 draws, importance weights

64 seeds, 6207 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 34.7% | 0.03 | 0.22 | 34.1% to 35.3% | 33 to 58% | 64 of 64 |
| UK GDP | Sum of medians | 38.4% | 0.07 | 0.55 | 36.6% to 39.5% | 33 to 58% | 64 of 64 |
| UK CPI | Posterior mean | 52.0% | 0.05 | 0.37 | 51.2% to 53.2% | 40 to 60% | 64 of 64 |
| UK CPI | Sum of medians | 59.8% | 0.07 | 0.59 | 58.4% to 61.7% | 40 to 60% | 42 of 64 |
