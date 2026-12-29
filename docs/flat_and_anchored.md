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

---

# Results

Added 29 December 2026, after the plan above was committed (9e3e5ad). One run:
`scripts/run_flat_and_anchored_evaluation.py`, written to
`results/flat_and_anchored.json`. The published baseline reproduced the committed
RMSE and coverage.

**The rule is not met, by one cell.** UK CPI two quarters ahead has a CRPS 2.1% above
the published forecast (2.4% without the 2020Q2 origin); the limit is 2%. The other
conditions hold. The recommendation is therefore not to adopt the combination.

| Condition | Result | Holds |
|---|---|---|
| 1. Better in both periods (mean CRPS ratio, 24 headline cells) | 0.914 to 2019Q4; 0.933 from 2020Q1 | Yes |
| 2. No headline cell above 1.02 | Worst 1.021, UK CPI CRPS at two quarters | **No** |
| 3. Better than either part | 0.927, against 0.935 for flat paths and 0.989 for the anchor | Yes |
| 4. 2 and 3 without 2020Q2 | Worst 1.023; 0.932 against 0.941 and 0.988 | **No**, for 2 |

CRPS against the published forecast, both changes together (below 1 is better):

| Quarters | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| UK CPI | 1.012 | 1.021 | 1.009 | 1.003 | 0.991 | 0.981 | 0.975 | 0.968 |
| UK GDP | 0.991 | 0.981 | 0.985 | 0.984 | 0.981 | 0.984 | 0.987 | 0.989 |
| Bank Rate | 0.851 | 0.788 | 0.773 | 0.780 | 0.795 | 0.817 | 0.840 | 0.859 |

- **Most of the gain is Bank Rate**, from the flat paths. UK GDP moves by 1 to 2%.
  Against the published forecast, the Bank Rate CRPS is significantly lower at one to
  four quarters (q from 0.02 to 0.04 over 64 cells), and sterling at seven and eight.
  No RMSE cell is. The q-values do not allow for the other forecast changes tried on
  these origins.
- **All eight variables, RMSE against a walk with drift:** the mean ratio goes from
  1.001 to 0.927, and 51 of 64 cells are below 1 (published: 35). None is significant
  after adjustment.
- **Without sterling and oil**, which improve by construction, the mean ratio goes from
  0.964 to 0.923, a gain of 4%. Without Bank Rate as well it goes from 0.965 to 0.956,
  a gain of 1%.
- **The miss is small:** 0.1 points over the limit, on one seed. In 16 other seeds the
  anchor's own ratio moved by 0.6 points from lowest to highest, so another seed could
  land on the other side. The rule used one seed, fixed beforehand, and it stands.
- **Coverage** of the raw 90% band goes from 0.786 to 0.795. The bands stay too narrow.
- **Short-horizon UK CPI is the cost.** Flat paths alone are worse still there (1.028 at
  two quarters). The anchor offsets this only from five quarters.

The current forecast under each option is in the results file. UK CPI in 2028Q4 is
2.92% published, 3.20% with flat paths, 2.39% with the anchor and 2.51% with both.
Outturns from 2026Q4 can score all four, and those quarters are the first clean test.
