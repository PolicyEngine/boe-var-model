# Anchoring UK CPI inflation at the 2% target: plan and rule

Written 28 December 2026 (Opus 5.6), and committed **before** any anchored
forecast was computed. Results go in a separate section at the end. The plan and
the rule above it are not edited afterwards.

## The question

The published model has no inflation anchor. Its largest companion eigenvalue is
1.004, so its CPI forecast stays near 3% in 2028 and 2029. Does it forecast
better if UK CPI inflation is brought back to the Bank's 2% target?

## Method: entropic tilting of the forecast distribution

At each origin we simulate the published model's forecast paths, as now. We then
reweight the paths so that **mean four-quarter UK CPI inflation 12 quarters ahead
equals 2%**. Among all weights that do this we take the ones closest to equal
weights (smallest Kullback-Leibler divergence): w_i ∝ exp(γ g_i), where g_i is
inflation on path i and γ solves the condition (Robertson, Tallman and Whiteman
2005, *JMCB*). Tallman and Zaman (2020, *IJF*) tilt BVAR forecasts to long-run
survey forecasts in this way.

- Every other variable and horizon moves only through its correlation with CPI
  inflation at quarter 12 on the simulated paths.
- Estimation, impulse responses, variance shares and the eigenvalue do not
  change. This anchors the forecast, not the model.
- The point forecast is the published one (posterior-mean coefficients) plus the
  change in the mean of the paths.

**Why not a steady-state prior (Villani 2009)?** The model is in log levels with
a near-unit root, so it has no steady state to put a prior on. A trend prior on
the CPI *level* would pull prices back to a path, which is price-level targeting,
not the Bank's remit. A growth-rate version would be a different model. The prior
for the long run of Giannone, Lenza and Primiceri (2019) shrinks towards long-run
relations but does not set where inflation settles.

## The anchor and what was known at each origin

| Choice | Value | Why, and when it was known |
|---|---|---|
| Inflation | 2% on the four-quarter CPI rate (1.980 log points) | The Chancellor set this target on 10 December 2003. The first origin is 2012Q1, so it was public at all 51 origins. The earlier 2.5% RPIX target is never used as an anchor; the code refuses an origin before 2003Q4 |
| Horizon | 12 quarters | The Bank publishes projections three years ahead, and has since well before 2012. By then policy has had time to act. It is also about the end of our own published table |
| Other variables | none | No official target exists for GDP growth, Bank Rate, sterling or oil. An anchor for them would have to be estimated or judged |

**Tightness.** There is no tightness setting to choose. The condition fixes one
mean exactly and leaves the spread to the model. A mean at target is what a
credible target implies; it does not say inflation will be 2%. Nothing is
searched.

**One sensitivity, fixed now:** the same condition at 8 quarters (two years)
instead of 12. It is reported whatever it shows and does not count towards the
rule.

## Evaluation

- **Same design as the published record:** `production_spec`, data to 2026Q3, 51
  origins (2012Q1 to 2024Q3), horizons 1 to 8, eight variables, 1,000 draws and 5
  paths per draw, seed 20260729. Quarters 1 to 8 of the baseline paths use the
  same random numbers as `results/coverage_evaluation.json`; quarters 9 to 12
  come from a second stream. The baseline must reproduce the committed RMSE and
  coverage, or the run stops. Published and anchored forecasts use the same paths.
- **Extension:** horizons 9 to 12, on the origins whose outturn exists (50 at
  nine quarters, 47 at twelve).
- **RMSE** against drift, no change and AR(1), with the Diebold-Mariano test in
  the Harvey-Leybourne-Newbold form and the Benjamini-Hochberg adjustment over 64
  cells, as now. The same test compares anchored with published.
- **CRPS** with the repository's `quantile_crps`, and the same test on its
  differences. The drift benchmark has no distribution in the current evaluation,
  so here it gets the textbook normal one: standard deviation of past quarterly
  changes s, variance s²(h + h²/n). This is for reporting and is not in the rule.
- UK CPI and UK GDP are scored on the log level, as in the published record.
  Four-quarter CPI inflation is reported beside it.
- All variables and horizons are reported, and 68% and 90% coverage.

## Rule for recommending adoption

Recommend adoption only if all three hold for the 12-quarter anchor.

1. **Better at long horizons.** The ratio of anchored to published CRPS for UK
   CPI is below 1 at 8 quarters, and its simple average over 8 to 12 quarters is
   below 1.
2. **No material loss at short horizons.** For UK CPI and UK GDP at each of 1, 2,
   3 and 4 quarters, neither the RMSE ratio nor the CRPS ratio is above 1.02.
3. **Not one origin.** Both still hold when the 2020Q2 origin is left out at every
   horizon.

If any fails, the recommendation is not to adopt, and no other setting is tried.
A pass is a reason to consider adoption. It is not evidence of significant skill
unless the adjusted tests say so.

## What had been seen when this was written

- The whole committed record: RMSE of the published model by variable and
  horizon. For UK CPI against drift it is 0.73, 0.85 and 0.99 at one, four and
  eight quarters. No cell is significantly better than drift.
- The current CPI path (3.76, 3.54, 2.92, 2.99% in the fourth quarters of 2026 to
  2029) and the Bank's (3.8, 4.0, 2.0, 1.8%).
- `docs/band_decision.md`: CPI outturns fell below the bands in 2014 to 2016 and
  above them in 2021 to 2023.
- The evaluations of λ and of flat sterling and oil paths.
- UK inflation since 2012, as everyone has. That cannot be unseen: the author
  knew it was near or below 2% before 2021 and far above it in 2022.

No tilted, conditioned or otherwise anchored CPI forecast had been computed.

Sources: [Chancellor's letter, annex, 10 December 2003](https://www.bankofengland.co.uk/-/media/boe/files/letter/2003/chancellor-letter-annex-101203.pdf);
[Tallman and Zaman, Cleveland Fed WP 18-09](https://www.clevelandfed.org/newsroom-and-events/publications/working-papers/2018-working-papers/wp-1809-combining-survey-forecasts-and-nowcasts-with-bvar-forecasts-using-relative-entropy);
[August 2005 Inflation Report, with three-year projections](https://www.bankofengland.co.uk/-/media/boe/files/inflation-report/2005/august-2005.pdf).
Robertson, Tallman and Whiteman, Villani, and Giannone, Lenza and Primiceri are cited from memory.
