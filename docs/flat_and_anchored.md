# Flat sterling and oil together with the 2% inflation anchor: plan and rule

Written 29 December 2026 (Opus 5.6), and committed **before** the combination was
run. Results go in a separate section at the end. The plan and the rule are not
edited afterwards.

## The question

Two opt-in changes to the forecast have each been tested alone. Holding sterling
and the oil price at their last value (`boe_var.conditional`) lowers the average
error, mostly for Bank Rate and sterling, and leaves UK CPI about 1% worse.
Bringing mean UK CPI inflation to 2% twelve quarters ahead
(`boe_var.long_run_anchor`) helps UK CPI at long horizons. Is the forecast better
with both?

## Why these two, in economic terms

- **Sterling and oil.** Exchange rates and oil prices are very hard to forecast
  better than by no change. The published model extrapolates them, and its
  sterling error at eight quarters is 1.39 times that of a walk with drift.
- **Inflation.** The Bank has a 2% target, and the model does not know it.

Neither has a setting to choose. The estimated model does not change.

## Method

At each origin and posterior draw, take the published paths, add the flat-path
shift for that draw (12 quarters), then reweight all the paths so that mean
four-quarter UK CPI inflation is 2% at quarter 12. The point forecast is the
published one, plus the flat-path shift at the posterior mean, plus the change in
the mean from the reweighting. Origins, seed, draws, paths and scores are those of
`docs/long_run_anchor.md`: 51 origins (2012Q1 to 2024Q3), horizons 1 to 8. The
published baseline must reproduce the committed RMSE and coverage, or the run stops.

Four forecasts are scored on the same random numbers: published, flat paths only,
anchor only, and both. Only "both" is the candidate.

## Rule for recommending "both"

The headline variables are UK CPI, UK GDP and Bank Rate, horizons 1 to 8: 24 cells.
Recommend it only if all four hold.

1. **Better in both periods.** The geometric mean of the 24 CRPS ratios to the
   published forecast is below 1 for origins to 2019Q4, and for origins from 2020Q1.
2. **No material loss.** None of the 24 RMSE ratios or 24 CRPS ratios to the
   published forecast, over all origins, is above 1.02.
3. **Better than either part.** Over all origins, the geometric mean CRPS ratio is
   below that of flat paths only and below that of the anchor only.
4. **Not one origin.** 2 and 3 still hold without the 2020Q2 origin.

Sterling and oil do not count, because flat paths improve them by construction. If
any condition fails, the recommendation is not to adopt it, and no other
combination is tried.

## What had been seen when this was written

Everything in `results/flat_path_evaluation.json` and `results/long_run_anchor.json`,
which use these same origins, so a pass was likely. Passing is therefore weak
evidence: it says the two gains add up, not that they will recur. No combined
forecast, and no CRPS of the flat-path forecast, had been computed.
