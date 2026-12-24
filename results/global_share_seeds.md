# Global shocks' share of UK variance, seed by seed

Written by `scripts/run_global_share_seeds.py`. Share of the four-quarter-ahead forecast-error variance due to the world demand, energy and supply shocks. Sample 1992Q1-2023Q2, as in `tests/test_validation.py`. The published shares use the sample to 2025Q1 and are in `results/summary.md`.

**Posterior mean** is the share on each accepted draw, averaged. The paper's Figure 4 plots it and the tests use it. **Sum of medians** adds rescaled per-shock medians. It is reported only: the "inside the band" column shows what a test on it would do.

## Pull-request gate: 40,000 draws, no importance weights

192 seeds, 2482 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 37.3% | 0.02 | 0.26 | 36.5% to 38.1% | 30 to 60% | 192 of 192 |
| UK GDP | Sum of medians | 41.8% | 0.04 | 0.52 | 40.3% to 43.0% | 30 to 60% | 192 of 192 |
| UK CPI | Posterior mean | 53.8% | 0.02 | 0.29 | 52.9% to 54.6% | 30 to 60% | 192 of 192 |
| UK CPI | Sum of medians | 62.3% | 0.04 | 0.54 | 61.0% to 63.9% | 30 to 60% | 0 of 192 |

## Nightly check: 20,000 draws, importance weights

192 seeds, 1244 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 34.9% | 0.05 | 0.66 | 33.2% to 36.5% | 33 to 58% | 192 of 192 |
| UK GDP | Sum of medians | 38.6% | 0.09 | 1.23 | 34.9% to 41.4% | 33 to 58% | 192 of 192 |
| UK CPI | Posterior mean | 52.0% | 0.05 | 0.75 | 49.3% to 54.0% | 40 to 60% | 192 of 192 |
| UK CPI | Sum of medians | 59.6% | 0.10 | 1.37 | 55.9% to 63.3% | 40 to 60% | 118 of 192 |

## Many draws: 100,000 draws, importance weights

64 seeds, 6203 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 34.8% | 0.03 | 0.26 | 34.2% to 35.6% | 33 to 58% | 64 of 64 |
| UK GDP | Sum of medians | 38.5% | 0.07 | 0.56 | 36.7% to 39.8% | 33 to 58% | 64 of 64 |
| UK CPI | Posterior mean | 52.1% | 0.04 | 0.36 | 51.1% to 52.8% | 40 to 60% | 64 of 64 |
| UK CPI | Sum of medians | 59.7% | 0.07 | 0.54 | 58.6% to 60.7% | 40 to 60% | 42 of 64 |
