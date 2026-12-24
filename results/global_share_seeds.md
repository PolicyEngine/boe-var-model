# Global shocks' share of UK variance, seed by seed

Written by `scripts/run_global_share_seeds.py`. Share of the four-quarter-ahead forecast-error variance due to the world demand, energy and supply shocks. Sample 1992Q1-2023Q2, as in `tests/test_validation.py`. The published shares use the sample to 2025Q1 and are in `results/summary.md`.

**Posterior mean** is the share on each accepted draw, averaged. The paper's Figure 4 plots it and the tests use it. **Sum of medians** adds rescaled per-shock medians. It is reported only: the "inside the band" column shows what a test on it would do.

## Pull-request gate: 40,000 draws, no importance weights

192 seeds, 2761 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 39.4% | 0.02 | 0.31 | 38.4% to 40.1% | 30 to 60% | 192 of 192 |
| UK GDP | Sum of medians | 44.0% | 0.04 | 0.58 | 42.5% to 45.4% | 30 to 60% | 192 of 192 |
| UK CPI | Posterior mean | 53.8% | 0.02 | 0.30 | 53.0% to 54.4% | 30 to 60% | 192 of 192 |
| UK CPI | Sum of medians | 62.1% | 0.04 | 0.55 | 60.6% to 63.4% | 30 to 60% | 0 of 192 |

## Nightly check: 20,000 draws, importance weights

192 seeds, 1380 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 37.0% | 0.04 | 0.60 | 35.4% to 38.8% | 33 to 58% | 192 of 192 |
| UK GDP | Sum of medians | 41.0% | 0.08 | 1.11 | 38.1% to 44.0% | 33 to 58% | 192 of 192 |
| UK CPI | Posterior mean | 52.4% | 0.06 | 0.77 | 50.5% to 54.1% | 40 to 60% | 192 of 192 |
| UK CPI | Sum of medians | 60.1% | 0.09 | 1.29 | 55.4% to 63.1% | 40 to 60% | 92 of 192 |

## Many draws: 100,000 draws, importance weights

64 seeds, 6906 accepted draws on average.

| Share | Statistic | Average | Standard error | One seed's noise | Lowest and highest | Band | Seeds inside the band |
|---|---|---|---|---|---|---|---|
| UK GDP | Posterior mean | 37.1% | 0.03 | 0.28 | 36.2% to 37.7% | 33 to 58% | 64 of 64 |
| UK GDP | Sum of medians | 41.0% | 0.07 | 0.60 | 39.8% to 42.8% | 33 to 58% | 64 of 64 |
| UK CPI | Posterior mean | 52.3% | 0.04 | 0.30 | 51.5% to 52.9% | 40 to 60% | 64 of 64 |
| UK CPI | Sum of medians | 59.9% | 0.07 | 0.55 | 58.4% to 60.9% | 40 to 60% | 35 of 64 |
