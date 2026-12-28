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

---

# Results

Added 28 December 2026, after the plan above was committed (a53b42b). One run:
`scripts/run_long_run_anchor_evaluation.py`, written to
`results/long_run_anchor.json`, which has every variable and horizon. The baseline
reproduced the committed RMSE and coverage.

**The rule is met. No single difference is statistically significant, and all of
the UK CPI gain comes from forecasts made before 2020.**

| Rule, 12-quarter anchor | All 51 origins | Without 2020Q2 |
|---|---|---|
| UK CPI, CRPS ratio at 8 quarters (below 1) | 0.958 | 0.956 |
| UK CPI, average CRPS ratio, 8 to 12 quarters (below 1) | 0.934 | 0.929 |
| Worst of 16 UK CPI and GDP ratios, 1 to 4 quarters (at most 1.02) | 1.000 | 1.000 |

## Accuracy

Below 1 favours the forecast named first. Horizon 12 has 47 origins.

| | Quarters | RMSE: published / drift | anchored / drift | anchored / published | CRPS: published / drift | anchored / drift | anchored / published |
|---|---|---|---|---|---|---|---|
| UK CPI | 1 | 0.726 | 0.723 | 0.997 | 0.765 | 0.758 | 0.990 |
| UK CPI | 4 | 0.850 | 0.846 | 0.996 | 0.877 | 0.860 | 0.980 |
| UK CPI | 8 | 0.994 | 0.979 | 0.985 | 1.044 | 1.000 | 0.958 |
| UK CPI | 12 | 1.024 | 0.985 | 0.962 | 1.054 | 0.964 | 0.915 |
| UK GDP | 1 | 0.995 | 0.995 | 1.000 | 0.937 | 0.937 | 1.000 |
| UK GDP | 4 | 0.983 | 0.982 | 1.000 | 0.946 | 0.943 | 0.997 |
| UK GDP | 8 | 0.952 | 0.948 | 0.996 | 0.924 | 0.908 | 0.983 |
| UK GDP | 12 | 0.989 | 0.974 | 0.985 | 0.956 | 0.912 | 0.954 |
| Bank Rate | 1 | 0.891 | 0.879 | 0.986 | 0.813 | 0.805 | 0.990 |
| Bank Rate | 4 | 1.015 | 1.002 | 0.987 | 0.984 | 0.981 | 0.997 |
| Bank Rate | 8 | 0.891 | 0.884 | 0.992 | 0.845 | 0.847 | 1.003 |
| Bank Rate | 12 | 0.789 | 0.784 | 0.995 | 0.761 | 0.762 | 1.001 |

All variables, CRPS ratio of anchored to published:

| Quarters | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| world_gdp | 1.001 | 0.999 | 1.000 | 1.001 | 1.000 | 0.999 | 0.997 | 0.993 | 0.987 | 0.981 | 0.971 | 0.959 |
| world_cpi | 0.993 | 0.988 | 0.982 | 0.979 | 0.978 | 0.976 | 0.976 | 0.974 | 0.966 | 0.960 | 0.958 | 0.959 |
| oil_price | 0.981 | 0.973 | 0.967 | 0.961 | 0.954 | 0.945 | 0.932 | 0.912 | 0.884 | 0.863 | 0.853 | 0.858 |
| bank_rate | 0.990 | 0.991 | 0.993 | 0.997 | 1.000 | 1.002 | 1.002 | 1.003 | 1.002 | 1.002 | 1.002 | 1.001 |
| eri | 0.993 | 0.988 | 0.981 | 0.976 | 0.967 | 0.958 | 0.949 | 0.944 | 0.941 | 0.939 | 0.936 | 0.935 |
| cpisa | 0.990 | 0.991 | 0.986 | 0.980 | 0.972 | 0.967 | 0.963 | 0.958 | 0.943 | 0.931 | 0.921 | 0.915 |
| cpi_energy | 0.986 | 0.977 | 0.971 | 0.966 | 0.961 | 0.953 | 0.945 | 0.936 | 0.914 | 0.891 | 0.873 | 0.859 |
| uk_gdp | 1.000 | 0.998 | 0.999 | 0.997 | 0.994 | 0.991 | 0.987 | 0.983 | 0.978 | 0.972 | 0.963 | 0.954 |

- **Significance: none.** Of 64 cells, none differs significantly from the published
  forecast after adjustment, in CRPS or RMSE. For UK CPI at 8 quarters the
  unadjusted p-value on CRPS is 0.16.
- **Against drift** the anchored forecast has the lower RMSE in 38 of 64 cells
  (published: 35), and is significantly better in none, as before. Against a
  random walk it is 36 (34), and against an AR(1) 31 (27).
- **Coverage** of the 90% band goes from 0.786 to 0.798, and for UK CPI from
  0.703 to 0.723. The bands are still too narrow.
- **Four-quarter CPI inflation:** CRPS ratio 0.980, 0.948 and 0.921 at 4, 8 and 12 quarters.

## Where the gain comes from

| UK CPI, CRPS ratio of anchored to published | 1 | 4 | 8 | 12 quarters |
|---|---|---|---|---|
| Forecasts made 2012Q1 to 2019Q4 (32) | 0.971 | 0.933 | 0.892 | 0.799 |
| Forecasts made from 2020Q1 (19; fewer at 12 quarters) | 1.006 | 1.010 | 0.999 | 1.018 |

In 2012 to 2014 the published model saw inflation of about 3% three years out, and
it turned out much lower. The anchor corrects that: those 12 forecasts supply 89% of
the net CRPS gain at 8 quarters and more than all of it at 12. From 2020 it neither
helped nor hurt much. So this is close to one episode, which the author knew about in advance.

## The current forecast

Median, per cent. Origin 2026Q3, seed 20260812, the published recipe (312 accepted
draws). The published column reproduces `results/forecast_vs_boe_obr.md`.

| Quarter | CPI: published | CPI: anchored (68%) | Bank, Nov 2026 | GDP: published / anchored | Bank Rate: published / anchored |
|---|---|---|---|---|---|
| 2026Q4 | 3.76 | 3.75 (3.31 to 4.18) | 3.8 | 2.15 / 2.15 | 3.79 / 3.79 |
| 2027Q4 | 3.54 | 3.33 (1.96 to 4.70) | 4.0 | 1.00 / 1.03 | 3.78 / 3.81 |
| 2028Q4 | 2.92 | 2.39 (0.72 to 4.08) | 2.0 | 1.35 / 1.35 | 3.56 / 3.46 |
| 2029Q4 | 2.99 | 2.18 (0.28 to 3.84) | 1.8 | 1.65 / 1.74 | 3.45 / 3.15 |

The lower CPI in 2028 and 2029 is imposed, not found: being nearer the Bank's figures
is no evidence for the anchor. Mean inflation is 2% in 2029Q3; the median is 2.16%
because the reweighted paths are skewed.

## Sensitivity: 2% at 8 quarters

Not part of the rule, and not a candidate. UK CPI CRPS against published is 0.985,
0.907 and 0.918 at 4, 8 and 12 quarters; again no cell is significant. For forecasts made
from 2020 it is slightly worse than published at every horizon (1.014 to 1.044).

## Limits

- **One quarter is pinned, not the long run.** The unit root is still there. Beyond
  the pinned quarter the forecast can drift back: with the 8-quarter condition the
  current median is 1.98% in 2028Q3 and 2.72% in 2029Q4.
- **At a few origins the weights lean on few paths.** The effective share is 10% of
  5,000 at worst and 96% at the median.
- Other variables move through correlations in the model's forecast errors. Those
  are not causal: the largest gains, in energy prices, oil and sterling, may reflect
  the same pre-2020 episode.
- Revised data, and 51 overlapping origins.
- **Check added after the result:** 16 other seeds (1 to 16) all meet the rule, with
  the 8-quarter UK CPI ratio between 0.953 and 0.959. This covers simulation noise
  only. The output is not stored.

## Recommendation

The rule says to recommend adoption, and it does: the anchor is a reasonable default
to consider for the **forecast**. It is not proof of skill. The case rests as much on
economics (the Bank has a target and the model ignores it) as on this record. New
quarters are the real test. Adopting it changes published forecasts, so it is
Vahid's decision; this change leaves it off.
