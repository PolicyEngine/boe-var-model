# Decisions

Dated modelling decisions, the evidence behind each, and what was left out.
Newest first. `docs/band_decision.md` is the longer note for the 90% band
(issue #12); `docs/improvements.md` tracks the toolbox-review items.

## 29 December 2026 (Opus 5.6; flat sterling and oil with the 2% anchor)

### Do not combine the two opt-in forecast changes (rule not met)

Together they lower the CRPS of UK CPI, UK GDP and Bank Rate by 7% on average, in
both periods, and by more than either alone. But UK CPI two quarters ahead is 2.1%
worse, and the limit fixed before the run was 2%. Nothing published changes. Plan,
rule and results: `docs/flat_and_anchored.md`.

## 28 December 2026 (Opus 5.6; a 2% anchor for UK CPI)

### Offer a forecast anchored at the 2% target (proposed, off by default)

Reweighting the forecast paths so that mean CPI inflation is 2% three years ahead
meets the rule fixed before the run. UK CPI CRPS is 4% lower at eight quarters and
UK CPI and GDP lose nothing at one to four. No difference is significant, and the
UK CPI gain comes from forecasts made before 2020. Nothing published changes.
Whether to use it in the published forecast is Vahid's decision. Plan, rule,
results and limits: `docs/long_run_anchor.md`.

## 27 December 2026 (Opus 5.6; the 2026Q3 data)

### Refresh the data and move the sample end to 2025Q3 (proposed)

**What.** Data to 2026Q3, with UK GDP from the ONS quarterly national accounts
of 22 December. The estimation sample now ends in 2025Q3, four quarters before
the data. That move was decided on 18 November for this refresh (decision 2
below). Vahid approved the FRED download on 27 December.

**The two changes, apart.** One run each, seed 20260812, 10,000 draws.

| One year ahead, posterior mean | Old data, to 2025Q1 | New data, to 2025Q1 | New data, to 2025Q3 (this change) |
|---|---|---|---|
| Accepted draws / effective sample size | 586 / 237 | 649 / 249 | 576 / 221 |
| UK GDP: global / domestic / unidentified | 34.1 / 41.8 / 24.1% | 33.6 / 41.0 / 25.4% | 34.8 / 41.1 / 24.1% |
| UK CPI: global / domestic / unidentified | 51.3 / 26.4 / 22.3% | 50.2 / 27.8 / 22.0% | 49.5 / 25.7 / 24.7% |
| Monetary-policy share of UK GDP / UK CPI | 10.7 / 9.0% | 9.1 / 9.7% | 10.0 / 8.7% |

The largest move in a group share between any two columns is 2.7 points, against
68% sets 23 to 39 points wide.

**What else moved.** No check in `results/evaluation.json` changes its verdict.
Raw 90% coverage goes from 0.781 to 0.786 and the held-out calibrated figure from
0.843 to 0.848, on 51 origins in place of 50. No forecast gains or loses skill
against drift or an AR(1). A one-standard-deviation rate rise is smaller, 7.9bp
on impact in place of 8.5bp. The reading of the latest quarter is a new one, for
2026Q3 (`results/forecast_summary.md`). The new forecast is in
`results/forecast_vs_boe_obr.md`.

**The two missed standards of 25 December are still missed.** World GDP moves
less than UK GDP after a UK rate shock on 79.5% of draws (79.4% before; the
standard is 80%). The nightly UK GDP share is 1.8 points inside its band, 2.9
one-seed standard deviations (1.9 and 2.8 before; the standard is 4).

**Left out on purpose,** so that the change can be read on its own: two more
degrees of freedom in the prior (issue #59), the ECB's adjusted HICP for the
euro-area leg, and the closer world proxies (issue #43).

**Kept as records:** `results/score_2026q3.md` scores the stored forecasts
against the first estimates and now names the dataset they used
(`data/vintages/2026-12-24/`). ONS has since revised 2026Q3 GDP growth.
`results/data_vintage_comparison.md` stays the record of the 24 December change.

## 25 December 2026 (Opus 5.6; the lag decay of the prior, issue #57)

### Correct the lag decay, keep λ = 0.2 (adopted)

**Vahid chose this option**: correct the decay, for the structural run and the
forecasts, and keep λ = 0.2. The scales and each run's θ setting stay as they
were. The comparison he chose from, with two alternatives, is in PR #55.

**The error.** Brignone and Piffer say they "follow Giannone et al. (2015)"
(p. 10). In that prior the *variance* of a lag coefficient falls with the square
of the lag (ECB Working Paper 1494, p. 11), so its standard deviation is
λ s_i / (l s_j). Our code had l² in the standard deviation. That shrank distant
lags much too hard. It was a coding mistake, not a choice. A test now pins the
standard deviation itself, the ratio of scales across variables and the decay
over four lags (`tests/test_bvar.py`); the old code fails it. An audit of the
rest of the prior found no other error of this kind. It found two smaller points,
in issue #59. One of them, two missing degrees of freedom, would move every
result slightly when it is fixed.

**Published run, old and new.** Seed 20260812, 10,000 draws. The last column
averages 256 seeds on the new prior (PR #55).

| | Old | New | New, average over seeds |
|---|---|---|---|
| Log marginal likelihood | −1765.3 | −1717.8 | same in every run |
| Accepted draws / effective sample size | 652 / 268 | 586 / 237 | 607 / 238 |
| Global share of UK GDP, one year | 37.7% | 34.1% | 34.9% |
| Global share of UK CPI, one year | 52.2% | 51.3% | 51.1% |
| Domestic share of UK GDP / UK CPI | 39.6% / 25.1% | 41.8% / 26.4% | 41.1% / 26.4% |
| Policy shock, Bank Rate: impact / 1 / 2 / 5 years, bp | 8.5 / 8.4 / 7.2 / 4.8 | 8.5 / 9.3 / 6.2 / 2.6 | 8.2 / 9.8 / 6.5 / 2.7 |
| Policy shock, UK CPI after 2 / 5 years | −0.16% / −0.21% | −0.27% / −0.31% | −0.25% / −0.30% |
| Policy shock, UK GDP after 2 / 5 years | −0.14% / −0.16% | −0.13% / −0.12% | −0.12% / −0.12% |
| Per 100bp on impact, UK CPI after 2 / 5 years | −1.9% / −2.5% | −3.1% / −3.7% | −3.1% / −3.7% |
| Per 100bp on impact, UK GDP after 2 / 5 years | −1.7% / −1.9% | −1.5% / −1.5% | −1.5% / −1.5% |
| Paper's medians inside our 68% / 90% set | 77% / 92% | 96% / 100% | 96% / 100% |

**Held-out forecasts, committed seed**

| | Old | New |
|---|---|---|
| 90% coverage, raw | 0.766 | 0.781 |
| 68% coverage, raw | 0.617 | 0.621 |
| 90% coverage, split sample | 0.825 | 0.843 |
| RMSE below the random walk with drift, of 64 | 47, none significant | 35, none significant |

**What it costs**

- **Forecasts are slightly worse.** Average CRPS is 2.4% higher over 16 seeds, or
  0.9% without the forecasts made in 2020Q2. Bank Rate is 14% worse; UK CPI is 7%
  better.
- **Bank Rate forecasts now do worse than no change beyond one quarter.** Their held-out RMSE against
  a random walk goes from 0.87, 0.99 and 0.99 to 0.99, 1.16 and 1.07 at one, four
  and eight quarters. The new forecast has Bank Rate falling to 3.15% by 2029Q3,
  where the old one stayed near 3.9%. Read that path with this record in mind.
- **The global share of UK GDP now fails its check**, 40% plus or minus 5 points,
  at the published seed (34.1%). It is a narrow miss: the average over seeds is
  34.9%, and 103 of 256 seeds would pass. We report the published seed and did not
  look for one that passes. The other five verdicts do not change.
- **The effect of Bank Rate on UK CPI is larger and very uncertain.** Per 100bp
  on impact, the 68% range taken draw by draw is −8.8% to −1.2% after two years
  and −9.4% to −1.5% after five.
- **The effect on UK GDP is no longer clear.** Its 68% band includes zero from two
  quarters after the shock. Before, it did not.
- **Without the Covid dummies the model forecasts much worse.** UK GDP eight
  quarters ahead has 1.62 times a random walk's RMSE, against 1.05 before. One
  forecast does this: the one made in 2020Q2, which carries the collapse forward,
  is 75% of the squared error. Without it the ratio is 0.97 (0.95 before), and for
  target quarters up to 2019Q4 it is 0.42 (0.45). The "ex-Covid" ratio in
  `results/rolling_evaluation.json` does not remove it: that drops target quarters
  in 2020Q1 to 2021Q2, not forecasts made then, and is itself 1.74 (0.94 before).
  The published forecasts use the dummies. The unemployment satellite's evaluation
  does not, and its error past four quarters rises from 1.4 to 2.0 times
  no-change. On all targets, Covid included, it is now worse than no-change one
  quarter ahead too (1.06 against 0.99). PR #55 did not measure these two.

**What did not change.** No threshold, evaluation rule or check. No archived
forecast round and no data vintage.

**Two standards the model no longer meets.** Both are kept as they were. Each is a
strict expected failure in the test suite: it is reported on every run, and the
suite fails if the model starts to meet the standard again.

| Test | Standard | Now | Before |
|---|---|---|---|
| `test_a_uk_rate_shock_barely_moves_world_gdp` | after two years, world GDP moves less than UK GDP on at least 80% of draws | 79.4%; averaged over 32 seeds 79.6%, and 11 of them pass (run 51686569954, at 3bd8352) | 91.0% |
| `test_the_nightly_uk_gdp_share_is_well_inside_its_band` | the average share is at least 4 one-seed standard deviations inside its band, 33% to 58% | 1.9 points, or 2.8 standard deviations | 4.0 points |

- **World GDP.** Two years after a UK policy shock, the median size of the world
  GDP response rises from 0.028 to 0.050. The UK response stays at 0.15. A UK rate
  change should hardly move world GDP, so this is a step in the wrong direction.
- **UK GDP share.** All 192 seeds are still inside the band, but the lowest is 33.2%
  against a floor of 33.0%. The nightly test runs seed 1, which is now the highest
  of the 192: 36.5%, against an average of 34.9%. So a nightly pass says little.

**Five recorded findings that changed.** These tests pin what the results say. Each
now pins the new reading.

| Test | Was | Is now |
|---|---|---|
| `test_monetary_policy_persistence_gap` | Bank Rate after five years above 0.4 of its impact rise | 0.30, still above the paper's ratio |
| `test_published_spec_needs_wider_gdp_bands_than_the_headline_spec` | the Covid dummies call for wider 68% UK GDP bands at 6 or more of 8 horizons | wider at one, two, three and five quarters, narrower at four, equal after that |
| `test_conformal_68_band_is_no_better_than_the_gaussian_factor` | conformal coverage no higher than the Gaussian's | no closer to 68%: 70.8% against 68.9% |
| `test_tags_and_text_follow_from_the_cells` | twelve statements true of the published run | three restated in `results/prior_sensitivity.md`, with the old wording listed |
| `test_no_forecast_figure_is_clear_of_simulation_noise` | the world CPI change of 24 December moves no forecast median by 0.015pp | the largest is 0.018pp; still none is clear of noise |

**Seed checks on the global shares** (`results/global_share_seeds.md`, sample to
2023Q2). Pull-request check: 37.3% for UK GDP
and 53.8% for UK CPI (39.4% and 53.8% before). Nightly check: 34.9% and 52.0%
(37.0% and 52.4% before). All 192 seeds pass both. The nightly UK GDP average is
now 1.9 points above the floor of its band.

**The two datasets compared again** (`results/data_vintage_comparison.md`). 256 seeds, both files
on the new prior. 7 of 163 numbers are clear of noise, none of them a forecast,
and the largest is a third of one run's noise. The mean change in a forecast
median is now up to 0.018pp (CPI in 2027Q3) and up to 0.024pp for a 68% band
edge; on the old prior these were 0.01pp or less and under 0.02pp. This file uses seeds
0 to 255 and gives 34.8% for the UK GDP share, with 113 seeds inside 35% to 45%.
PR #55 used other seeds, starting from the published one: 34.9% and 103.

**Runs.** GitHub Actions run 51682850289, at commit c90ef4c. The model code, the
data and every script that draws are unchanged since that commit.

**Not regenerated.** `results/score_2026q3.md`, the stored forecasts it scores and
the archived rounds: they record what was published at the time.
`results/ecb_seasonal_check.md` and `data/vintages/world_cpi_rule_comparison.csv`: they
do not use the prior. Earlier entries in this file keep the figures of their day.

## 24 December 2026 (Opus 5.6; the statistic behind the variance-share checks)

### Test the global shares on the paper's statistic (adopted)

**We changed the statistic after seeing the result.** On the old one, the
global share of UK CPI variance was 0.622 without importance weights and 0.601
with them, against a ceiling of 0.60. On the new one it is 0.524 with them.
Those three figures are from the data before the full-quarter rule; the table
below has the current ones, which read the same.
**Vahid approved the change on 24 December 2026**, shown these figures rounded
(60 to 62% against 60%, and 52%).

**What changed.** The tests asked about a renormalised sum of per-shock
medians. They now ask about the posterior mean of the group share: the shocks'
share of total variance on each accepted draw, then averaged. The UK GDP and
UK CPI checks both use it, on pull requests and nightly. The pull-request
check gates. A nightly failure fails the nightly run (it was report only until
later the same day).

**Why.** It is the statistic the paper's Figure 4 plots ("the mean of the sum
of the decomposition into each identified shock", Section 3.2), and its "around
40%" and "50%" are read against that figure. The published shares in
`results/summary.md` and `results/evaluation.json` already used it. The sum of
medians is not the share on any draw: medians do not add to 1, and rescaling
them raises the identified shares.

**What did not change.** The bands: 30% to 60% on pull requests, and 33% to
58% (UK GDP) and 40% to 60% (UK CPI) nightly. The draws: 40,000 and 20,000.

**What each check catches.** The band catches grouping errors, such as a shock
put in the wrong group. The committed seed-1 row is the regression pin: each
test must match it within 0.001. Dropping the importance weights leaves the
nightly shares inside their bands, and only the pin notices.

**A pass is not luck.** Over seeds 1 to 192, both checks pass every time; seed
1 is the test's own. From
`results/global_share_seeds.md`, on the full-quarter world CPI data and the
prior before issue #57 (the file has since been rerun; new figures are in the
entry of 25 December):

| Global share, average over seeds | UK GDP | UK CPI | Seeds inside the bands |
|---|---|---|---|
| Pull request, posterior mean (tested) | 39.4% | 53.8% | 192 of 192 |
| Nightly, posterior mean (tested) | 37.0% | 52.4% | 192 of 192 |
| Pull request, sum of medians (reported) | 44.0% | 62.1% | UK CPI: 0 of 192 |
| Nightly, sum of medians (reported) | 41.0% | 60.1% | UK CPI: 92 of 192 |

At 100,000 weighted draws the UK CPI share is 52.3% (standard error 0.04
points, 64 seeds). The output behind 0.524 was never stored. This file replaces it:
52.4% at the nightly draws, 52.3% at 100,000. It comes from
GitHub Actions run 51650387879 (its share jobs; the run's test job failed
because this file did not exist yet).

**What this costs.** The old statistic is reported in that file and no longer
gates, so its strict expected failure and the pin at 0.622 are removed. The
posterior band stays wide (`results/summary.md`), so a mean inside the test's
band is weak evidence of closeness to the paper.

## 24 December 2026 (Opus 5.6; full quarters in world CPI, issue #41)

### Average monthly data over full quarters only (adopted)

**Vahid approved this rule on 24 December 2026**, including the interpolated
October 2025 value.

**The problem.** World CPI treated three part quarters as whole ones: 1996Q4
for the euro area (December alone), 2025Q4 for the United States (October was
never published) and 2025Q2 for China (April alone).

**Two versions of the rule were built** from the same cached raw files. Change
in quarterly world CPI growth, seasonally adjusted, in points:

| | 1997Q1 | 2025Q2 | 2025Q4 | 2026Q1 | Quarters moving over 0.01 |
|---|---|---|---|---|---|
| Quarterly splice, as issue #41 was written | +0.415 | +0.100 | −0.112 | −0.109 | 48 |
| **Monthly splice (adopted here)** | +0.131 | +0.111 | −0.015 | +0.026 | 10 |

- *Quarterly splice.* Drop every part quarter. German CPI then supplies all of
  the euro area's growth into 1997Q1, and the United States leaves world CPI
  for two quarters.
- *Monthly splice.* German monthly growth fills October and November 1996 only.
  October 2025 in the US series is interpolated. China leaves in 2025Q2, when
  its months run out.

**Why the monthly splice.** The reason is method, not results: it replaces only
the missing months. The quarterly splice brings in a German rise into 1997Q1 (0.93%
over December) that euro-area prices did not have (0.49%), and it drops a
country with 25% of the weight because one month is missing. The choice was
made before any artefact was regenerated on either version.

**The interpolated value.** US CPI for October 2025 is set to 324.654, the log
midpoint of September and November. The true value was never published, so
nobody can check it. An error of 0.1% in that month would move the 2025Q4
average by 0.03%, and world CPI growth by about 0.008 points.

**Note, 25 December 2026.** Figures here are on the prior before issue #57. The
files they cite have since been rerun on the corrected prior. Still no forecast
figure is clear of noise, but the mean changes are a little larger (entry of
25 December).

**What it changes.** No forecast figure moves by more than simulation noise. The
published recipes were run on both datasets with 256 seeds
(`results/data_vintage_comparison.md`). The mean change is 0.01pp or less for
every CPI, GDP, Bank Rate and unemployment median and under 0.02pp for every
68% band edge. Six of 163 numbers are clear of noise, and all six are small:
the largest is world demand's share of UK GDP variance, up 0.24 points, a third of the
noise in one run. The single published run moves more than that (731 accepted draws become
652; the global share of UK CPI goes from 49.9% to 52.2%), because a new
dataset gives a new set of accepted draws. On the published specification,
scored in levels, no forecast changes side of its 68% or 90% band. Scored on
year-on-year growth, two do: one UK CPI outturn five quarters ahead and one UK
GDP outturn seven quarters ahead move inside the 90% band (coverage 58% to 60%
and 74% to 76% of 50 origins). The factors that widen a year-on-year fan at
those two points fall from 2.04 to 1.95 and from 1.46 to 1.40
(`results/coverage_evaluation.json`). No verdict in
`results/evaluation.json` changes. In the prior grid, 4 of 84
tags change; each cell is one seed, so that may be noise.

**What the build now checks.** It stops when a series ends a quarter early,
because the check for missing values covers the whole window, 1992Q1 to 2026Q2,
where it used to end at 2025Q1.

**Left out.** Dropping October 2025 without filling it (the quarterly splice);
Germany's own index in place of HICP before 1997, which stays a stand-in for
the area either way.

## 24 December 2026 (Opus 5.6; seed-dependent checks)

### The UK CPI variance-share gate (corrected; the statistic changed later that day, see above)

**The pull-request gate on the global share of UK CPI variance was passing by
luck.** The gate asks that the share (renormalised sum of per-shock medians,
four quarters, sample to 2023Q2, no importance weights) is between 0.30 and
0.60. At 600 draws it failed for 129 of 192 seeds. With enough draws the share
is 0.622, above the ceiling. The ceiling is unchanged and is now a strict
expected failure; the floor still gates, and a pin at 0.622 ± 0.025 catches a
rise. With the importance weights the same statistic is 0.601, on the ceiling,
so the check passes or fails by seed. Neither is a published number: the
published global share of UK CPI is the posterior mean, 49.9%
(`results/summary.md`; 52.2% on the full-quarter world CPI of the entry above).

**Where the counts come from.** None of these outputs is stored in the
repository.

- 129 of 192 seeds: GitHub Actions run 51596601833, with
  `scripts/scan_test_seeds.py`. All 129 failures were UK CPI over the ceiling.
- 0.601: run 51594563298, the mean of 52 seeds at 100,000 draws.
- No failure of the corrected gate in 96 other seeds: run 51602179341.
- 0.622: a local run, not Actions, the mean of 8 seeds at 20,000 draws.

## 24 December 2026 (Opus 5.6; importance weights)

### Count the valid relabellings in the importance weights (corrected)

**The error.** `permutation_search` tries every ordering of the shocks within
a block and keeps one of the n valid ones at random. A rotation is then
proposed 1/n times as often as it should be, so its importance weight must be
multiplied by n. The code left n out, and `docs/improvements.md` item 3 said
no weight was needed. That is true only when n is the same for every draw.

**Where it matters.** n is the product of the counts in the three blocks. In
the published run the UK block always has 2 valid orderings and the world
supply block 1. The world block has 1 on 461 of the 731 accepted draws and 2
on 270, when the unidentified global shock also looks like a demand or energy
shock. Those 270 draws had half the weight they should have.

**Evidence.** On a made-up covariance matrix, plain rejection sampling (no
permutation search, so no such weight) is the reference. The corrected
weights match it and the old ones do not
(`tests/test_identification.py::test_relabelling_weight_matches_plain_rejection_sampling`).

**What it changes.** The draws, the accepted set and the random numbers are
the same; only the weights differ. The old code, rerun first on GitHub
Actions, reproduced the committed run (731 accepted, ESS 333.3).

| Published run | Before | After |
|---|---|---|
| Accepted draws / ESS | 731 / 333.3 | 731 / 302.4 |
| UK GDP at one year: global / domestic / unidentified | 37.6 / 39.0 / 23.4% | 36.8 / 39.1 / 24.2% |
| UK CPI at one year: global / domestic / unidentified | 52.0 / 24.8 / 23.2% | 49.9 / 25.3 / 24.8% |
| Monetary policy share of UK GDP, one year | 11.2% | 11.5% |
| Paper median inside the 68% / 90% set | 76.5% / 92.9% | 76.2% / 92.4% |
| Panels with the paper median inside 90% throughout | 41 of 48 | 40 of 48 |

The panel that leaves is UK CPI after a world demand shock (18 of 21
quarters inside). The UK CPI share moved towards the paper's 50% and the UK
GDP share away from its 40%. Neither was the reason for the change.

**Forecasts move too.** The published fan uses the identified, weighted
draws, so it is not a plain reduced-form forecast. The move is within
seed-to-seed noise: at most 0.04pp on the CPI and GDP medians in
`results/forecast_vs_boe_obr.md`. The forecast-revision run's ESS falls from
185.6 to 166.8.

**What does not depend on the weights.** Coverage, coverage by origin, the
rolling evaluation, λ sensitivity, the Covid volatility evaluation and the
unemployment satellite validation use plain posterior draws and never call
the identification code. One test runs coverage and the rolling evaluation
with that code broken, and another checks the other scripts' source
(`tests/test_identification.py`). Archived forecast rounds were made with the old weights and are
left as they were. Older entries below quote the old weights.

**Limits of the weight (added after the review of #50).** Leaving out the lag
coefficients is exact only while every zero restriction is on the impact
matrix. The code now refuses any other kind. It also drops, and counts, a
draw whose Sigma has a condition number over 100,000, where the weight would
be finite but wrong. No published draw comes near that: the largest is under
10,000, and the accepted draws and their weights are bit-identical in every
published recipe.

## 25 November 2026 (Fable 5.2 validity round; issue #11)

### Impulse responses against the paper's Figures 2–3: measured, and one open decision

**What was done.** The paper publishes its impulse responses only as
figures. Their medians were read from the vector drawing in the PDF
(`scripts/extract_paper_irf_medians.py`,
`data/external/brignone_piffer_2025_fig2_fig3_irf_medians.csv`; method,
checks and limits in `data/external/README.md`). The published run's
impulse responses are pinned in `results/irf_reference.json` and compared
in `results/irf_vs_paper.md`. The gates are in
`tests/test_irf_benchmark.py`.

**Provenance is a decision for Vahid.** Issue #11 says reference numbers
must not be read off figure pixels. These were not read off pixels: the
medians are path coordinates in the file, good to half a 0.12 pt grid step.
But the y-axis tick values are transcribed by hand from a rendering, and
the authors have not confirmed anything. The transcription is checked four
ways against the drawing and three ways against the paper (Table 2 zeros,
Table 2 signs, the prose of section 3.1), and all pass. If that is not
acceptable as a reference, delete the CSV and the `paper_comparison` block;
the pinned `irf` block and its tests stand on their own.

**What the comparison shows** (published run, 731 accepted draws):

- On impact the two agree. For 22 of the 23 responses Table 2 restricts in
  sign, this replication's median is 0.94–1.57 times the paper's (median
  1.21). The exception is world supply → UK CPI (−0.13% here, −0.04% in the
  paper).
- The paper's median is inside this replication's 90% set at 93% of 1,008
  points, inside the 68% set at 76%, and the medians share a sign at 84%.
- Seven of 48 panels have the paper's median outside the 90% set at some
  quarter. Five involve a world series that is a proxy here (four world
  CPI, one world GDP); the other two are UK demand → oil price and UK
  monetary policy → UK CPI.
- The largest economic difference is persistence. After a monetary-policy
  shock the paper's Bank Rate response is 8bp on impact and 1bp after five
  years; here it is 9bp and 5bp. The paper's UK CPI response is −0.42%
  after five years; here −0.20%.

**Correction, 25 December 2026.** Every run in this entry used a prior that
shrank distant lags too hard (issue #57; entry above). The case it makes for
λ near 1 largely reflected that mistake. With the decay corrected, the marginal
likelihood peaks at λ = 0.42, λ = 1.04 fits worse than λ = 0.2 (−1735.4 against
−1717.8), and λ = 0.2 already puts the paper's median inside our 68% set at 96%
of points. The text below is kept as written.

**What explains the gap.** The same run with one setting changed at a time
(10,000 draws, seed 20260812; GitHub Actions run 45517819776, macOS leg;
`scripts/run_irf_reference.py --est-end 2023Q2`, `--lam 1.04`, `--lags 2`,
each with `--out-json` and `--out-md` pointing away from `results/`):

| Run | Accepted / ESS | Paper median inside 68% / 90% set | Same sign | Distance between medians, median / mean panel | Impact ratio (median) | MP → Bank Rate, h0 / h20 (bp) | MP → UK CPI, h20 (%) | World supply → UK GDP, h20 (%) |
|---|---|---|---|---|---|---|---|---|
| Paper (read from the figures) | 10,000 accepted | | | | | 8.1 / 0.8 | −0.42 | 0.13 |
| Published: to 2025Q1, λ 0.2, 4 lags | 731 / 333 | 76% / 93% | 84% | 33% / 46% | 1.21 | 9.1 / 5.0 | −0.20 | −0.11 |
| Sample to 2023Q2 (the paper's) | 709 / 349 | 80% / 95% | 83% | 36% / 45% | 1.25 | 9.3 / 5.2 | −0.18 | −0.10 |
| λ = 1.04 (the optimum on the wrong decay) | 607 / 251 | 98% / 100% | 90% | 25% / 35% | 1.05 | 6.5 / 1.1 | −0.35 | 0.01 |
| 2 lags | 763 / 371 | 73% / 88% | 82% | 38% / 48% | 1.28 | 12.5 / 5.7 | −0.18 | −0.12 |

"Distance between medians" is the mean absolute difference over the 21
quarters as a share of the paper's largest response in the panel. Unlike
the "inside" shares it does not improve just because a looser prior widens
the sets.

- The longer sample is not the cause, and nor is the lag length.
- The prior tightness is the one setting tried that moves the replication
  towards the paper, and it does so on every measure: sign agreement, the
  distance between medians, impact magnitudes, and the persistence of the
  monetary-policy responses.
- This is consistent with what the paper says about its prior, though the
  paper does not say how it set the tightness. It cites Giannone, Lenza
  and Primiceri (2015), whose method chooses the tightness from the data.
  λ = 0.2 is a conventional fixed value. On the current data the marginal
  likelihood is highest at λ = 1.02 for the replication specification
  (log marginal likelihood −1696.2, against −1766.0 at λ = 0.2, a gap of
  70) and at about 0.97 for the forecast specification (−1786.4 against
  −1856.8). Recomputed 25 Nov with `bvar.optimize_hyperparameters` and
  `BVAR.log_marginal_likelihood`; the 1.04 used in the runs above is the
  value found before the world CPI adjustment, and the likelihood there
  is within 0.1 of the maximum.
- It does not close the gap entirely, and the world series are still
  proxies.

**Decision needed (settled on 25 December 2026: λ stays at 0.2, entry above).**
Whether to move the published replication, and the forecasts built on the same prior, from λ = 0.2 to the
marginal-likelihood optimum. For: consistent with the method the paper
cites, closer to its figures, and a higher marginal likelihood. Against: it changes every
published impulse response, FEVD share and forecast, and fewer draws are
accepted (607 against 731).

The effect on the forecasts was measured separately (PR #39,
`results/lambda_sensitivity.md`: the committed coverage and rolling
evaluations re-run with λ as the only change). At λ = 1.04 the raw 90%
bands are 17% wider and cover 0.795 of year-on-year outturns against 0.771,
so a looser prior does not fix the bands. Accuracy moves in both
directions: UK CPI improves (CRPS 8% lower), Bank Rate is 37% worse, world
GDP 19%, the exchange rate 17%, UK GDP 3%, and the average over the eight
variables is 10% worse. At λ = 0.5 UK CPI improves by 7%, UK GDP is
unchanged and the average is 2% worse. So the setting closest to the
paper's impulse responses is not the one that forecasts best on average.
The structural replication and the forecasts could carry different priors
(they already differ in θ); that is the choice to make. Nothing published
changes in this round.

## 18 November 2026 (Fable 5.2 review round; PR #34)

### 1. World CPI: seasonally adjust the proxy (adopted)

**Decision.** Adopt the time-varying seasonal adjustment of the world CPI
proxy (`seasonal_adjust_tv`, 11-year window) and regenerate every artefact
on it.

**Why.** The proxy averages euro-area HICP and German CPI, which are not
seasonally adjusted at source. Quarterly world CPI growth then has a
seasonal pattern that the VAR does not absorb, and the pattern drifts, so
constant factors do not remove it. One-way F test of quarterly log growth
across the four quarters, by era (recomputed 18 Nov from
`data/boe_var_data_world_cpi_nsa.csv` and `data/boe_var_data.csv`):

| Era | Unadjusted: F (p) | Adjusted: F (p) | Unadjusted mean growth Q1 / Q2 / Q3 / Q4 |
|---|---|---|---|
| 1993Q1–2004Q4 | 5.09 (0.004) | 0.38 (0.77) | 0.76 / 0.62 / 0.33 / 0.39 |
| 2005Q1–2014Q4 | 6.82 (0.001) | 0.03 (0.99) | 0.30 / 0.94 / 0.18 / 0.49 |
| 2015Q1–2021Q4 | 6.54 (0.002) | 0.39 (0.76) | −0.05 / 0.96 / 0.18 / 0.51 |
| 2022Q1–2025Q1 | 0.90 (0.48) | 0.06 (0.98) | 0.84 / 1.66 / 0.79 / 0.77 |
| 1993Q1–2025Q1 | 9.21 (<0.001) | 0.02 (1.00) | 0.46 / 0.89 / 0.29 / 0.48 |

The same test on the VAR's world CPI residuals fails on the unadjusted data
and passes in every era on the adjusted data
(`tests/test_data_seasonality.py`). The adjustment changes year-on-year
world CPI inflation by at most 0.09pp, so it removes the within-year
pattern and leaves the signal.

**The criterion was the seasonality test, not closeness to the paper.** The
paper's FEVD cannot settle it, because one share moves towards the paper
and one moves away:

| UK CPI forecast-error variance, 1 year ahead | Unadjusted | Adjusted | Paper (about) |
|---|---|---|---|
| Identified global shocks | 41.5% | 52.0% | 50% |
| Identified domestic shocks | 36.8% | 24.8% | 40% |
| Unidentified | 21.7% | 23.2% | 20% |

The paper's three round figures (section 3: global about 50% of UK CPI,
domestic about 40%, identified shocks about 80% of the variance of most
domestic variables) do not add up exactly, so they are a rough guide, not
a target.

**What it changes.** Replication: 765 accepted draws (ESS 368) become 731
(ESS 333). The reading of the latest quarter (2026Q2) changes for one
shock: the probability that the world supply shock was positive moves from
0.28 to 0.55, so "likely a negative world supply shock" becomes "no call".
Fan medians move by less than seed-to-seed noise (0.1–0.17pp), except CPI
in 2026Q3 (about −0.04pp). Mean 90% coverage moves from 0.773 to 0.766 and
the held-out calibrated figure from 0.827 to 0.825; `docs/band_decision.md`
is refreshed and lists both sets.

**Costs, stated.** The filter is two-sided and fitted on the full sample,
so the rolling and coverage evaluations carry a little look-ahead in this
one series, and the end-point factors will revise as data arrive. The
domestic share of UK CPI variance is now further from the paper than
before.

**Not done.** Seasonally adjusted euro-area and German CPI at source would
be the cleaner fix. It needs a new download, which this round did not make.

**Update, 19 Nov 2026 (Opus 5.5 (Fable limit)).** The ECB's working-day and
seasonally adjusted euro-area HICP was downloaded (`data/external/`). Over
1997Q2-2025Q2 the seasonal component it removes from the euro-area leg
correlates 0.95 with what this filter removes from the proxy, and a variant
built on it also passes the seasonal gate in every era
(`results/ecb_seasonal_check.md`). The production column stays as it is: the
two differ by at most 0.16pp in year-on-year world CPI inflation, a switch
would also need the pre-1997 German backcast and the China leg adjusted at
source, and Destatis's adjusted CPI was not obtainable without a GENESIS
login. Revisit at the next data refresh.

### 2. Estimation sample end: stays 2025Q1 until the next data refresh

**Decision.** Keep `--est-end 2025Q1` for the committed artefacts. Move it
to "last data quarter minus four" at the next data refresh (2026Q3 data),
in the same PR that regenerates everything on the new data.

*Done on 27 December 2026: the sample now ends in 2025Q3 (entry above).*

**Why.** The paper reserves the last year of data. With data to 2026Q2
that rule gives 2025Q2; the repo's 2025Q1 was set when the data ended in
2026Q1 and was not moved at the 6 November refresh. Moving it now would
regenerate every artefact a second time on top of decision 1 and make the
before/after of the seasonal adjustment unattributable.

**Evidence that it is immaterial.** The replication was rerun on 18 Nov
with `--est-end 2025Q2` and nothing else changed (10,000 draws, seed
20260812, adjusted data; not committed):

| Posterior mean, 1 year ahead | 1992Q1–2025Q1 (committed) | 1992Q1–2025Q2 |
|---|---|---|
| Accepted draws / ESS | 731 / 333.3 | 687 / 310.8 |
| UK GDP: global / domestic / unidentified | 37.6 / 39.0 / 23.4% | 37.9 / 38.6 / 23.5% |
| UK CPI: global / domestic / unidentified | 52.0 / 24.8 / 23.2% | 53.1 / 25.7 / 21.2% |
| Monetary-policy share of UK GDP / UK CPI | 11.2 / 7.2% | 9.6 / 8.0% |

The largest move in a group share is 2.0 points (UK CPI unidentified),
against 68% credible intervals 25 to 35 points wide. No reading changes.

Reproduce: `python scripts/run_replication.py --draws 10000 --accepted 10000
--est-end 2025Q2` (it overwrites `results/summary.md`; restore it
afterwards).

### 3. November 2026 MPR comparator: not transcribed

The repo holds no November 2026 MPR figures: `results/forecast_vs_boe_obr.md`
compares against the July 2026 MPR and the March 2026 EFO, transcribed by
hand at the time. Transcribing the November MPR means fetching it, which
this round did not do. The comparison document says which vintage it uses.

**Update, 19 Nov 2026 (Opus 5.5 (Fable limit)): done.** Table 3.B of the
November MPR is in `data/external/boe_mpr_2026_11_table_3b.csv`, and the
comparison at its Q4 quarters is a new dated section of
`results/forecast_vs_boe_obr.md`. The older July sections are kept as they
were.

### 4. Scoring the 2026Q3 forecasts: not done

`data/boe_var_data.csv` ends in 2026Q2, so the 2026Q3 outturn is not in the
repo. Scoring needs a data download. When it is made, append the score as
a new record; do not rewrite the stored forecasts.

**Update, 19 Nov 2026 (Opus 5.5 (Fable limit)): done.** The first outturns
(ONS 12, 17 and 18 Nov; BoE IADB) are in `data/external/uk_outturns_2026q3.csv`,
and `results/score_2026q3.md` scores the two archived site rounds that
forecast 2026Q3, without changing them. GDP 1.94% and CPI 3.11% fall inside
the 68% band of both rounds; unemployment, 4.64%, is just inside the 90% band
of the 17 Nov run, which no round archived. One quarter is not evidence of
skill. `data/boe_var_data.csv` still ends in 2026Q2; the 2026Q3 data refresh
is a separate step.

### 5. UK CPI band coverage is quoted in the README

The README's "Known failures" quoted band coverage for UK GDP only. It now
also gives UK CPI: the raw 90% band for year-on-year UK CPI inflation
covers 76% of outturns one quarter ahead and 56% at eight quarters; the
68% band covers 56% and 46% (`results/coverage_evaluation.json`,
`production_spec.coverage_yoy`, `cpisa`). Before the seasonal adjustment
the 90% figures were 78% and 54%.

## 29 December 2026: two marks checked, nothing changed

The legend of the paper's Figure 4 mislabels at least one shock, and a forecast
with no error would pass only 13 of the 64 forecast tests, against 32 needed.
Evidence and limits: `docs/paper_figure4_labels.md`. Whether the scorecard
keeps those two verdicts is a decision for PolicyEngine/macro.
