# Decisions

Dated modelling decisions, the evidence behind each, and what was left out.
Newest first. `docs/band_decision.md` is the longer note for the 90% band
(issue #12); `docs/improvements.md` tracks the toolbox-review items.

## 24 December 2026 (Opus 5.6; the Minnesota prior: lag decay and tightness)

### Correct the lag decay, and at which tightness (decided on 25 December 2026: B)

**Decision.** Vahid chose B for the structural run and the forecasts: correct the
decay, keep λ = 0.2. PR #58 implements it. This entry stays as the evidence
behind the choice and is not updated further.

**Nothing published changes here.** This replaces the question left open on
25 November (below). That question asked about λ alone, on a prior with the
wrong lag decay. Its optimum, λ = 1.02 to 1.04, is retired.

**The error (issue #57).** Brignone and Piffer say "we follow Giannone et al.
(2015)" (p. 10). In that prior the variance of a lag coefficient falls with the
square of the lag (ECB Working Paper 1494, p. 11), so its standard deviation is
λ/lag. The pandemic-prior paper that Brignone and Piffer also follow has the same
decay (Cascaldi-Garcia, IFDP 1352, equation 3). `src/boe_var/bvar.py` uses
λ/lag², which shrinks distant lags much harder. This is an implementation error
against the method the paper cites, not a choice we made.

**The three priors** (a fourth, D, is below)

| | Lag decay (standard deviation) | λ | Log marginal likelihood |
|---|---|---|---|
| A, published | λ/lag² | 0.2 | −1765.3 |
| B, decay corrected | λ/lag | 0.2 | −1717.8 |
| C, decay corrected, λ at its optimum | λ/lag | 0.42 | −1701.3 |

Correcting the decay alone gains 47.5. Moving λ to its optimum adds 16.5.

**In short**

- **The data favour the corrected decay clearly.**
- **C forecasts worse than B**: 6.5% worse on average CRPS, 3.2% without the
  2020Q2 origin.
- **B forecasts slightly worse than A**: 2.4%, mainly from Bank Rate, world GDP
  and the exchange rate.
- **The policy shock moves UK CPI more**: by half as much again under B, and
  nearly double under C.
- **One evaluation check gets worse under B and C**: the global share of UK GDP.

**Structural results.** 10,000 posterior draws per run and 256 seeds per prior,
the first being the published seed. Figures are averages over seeds; brackets
give the standard deviation of one run. The standard error of a difference is
about 0.1 points on a share. Shares are posterior means, four quarters ahead.

| | A | B | C |
|---|---|---|---|
| Accepted draws | 685 (25) | 607 (24) | 613 (22) |
| Effective sample size | 280 (21) | 238 (20) | 226 (20) |
| UK GDP, global share, with 68% band | 36.9% (0.9), 22 to 51 | 34.9% (0.9), 21 to 48 | 33.7% (0.9), 20 to 46 |
| UK GDP, domestic share, with 68% band | 39.0% (0.9), 20 to 56 | 41.1% (1.1), 22 to 59 | 43.2% (1.2), 23 to 61 |
| UK CPI, global share, with 68% band | 51.7% (1.0), 34 to 67 | 51.1% (1.2), 34 to 67 | 50.7% (1.2), 34 to 67 |
| UK CPI, domestic share, with 68% band | 25.8% (0.7), 13 to 38 | 26.4% (0.8), 13 to 39 | 27.2% (0.9), 14 to 39 |
| UK GDP: supply, demand, policy | 17.4, 11.5, 10.1 | 18.7, 12.6, 9.8 | 19.1, 13.7, 10.3 |
| UK CPI: supply, demand, policy | 11.0, 7.4, 7.4 | 10.6, 6.9, 8.9 | 10.2, 6.7, 10.4 |
| Paper medians inside our 68% / 90% set | 79% / 93% | 96% / 100% | 98% / 100% |

The order of the UK shocks for UK GDP is supply, demand, policy under all three.
For UK CPI, policy moves up from level with demand (A), to second (B), to level
with supply (C).

**The policy shock: is the CPI effect really larger?** Yes. The response of CPI
itself grows; a smaller rise in Bank Rate explains less of it. One-standard-
deviation shock, median and 68% band:

| | A | B | C |
|---|---|---|---|
| Bank Rate, bp: impact / 1 / 2 / 5 years | 8.9 / 9.3 / 7.8 / 5.0 | 8.2 / 9.8 / 6.5 / 2.7 | 7.5 / 8.9 / 3.9 / 1.7 |
| UK CPI after 2 years, % | −0.16 (−0.29 to −0.06) | −0.25 (−0.40 to −0.11) | −0.31 (−0.48 to −0.15) |
| UK CPI after 5 years, % | −0.21 (−0.35 to −0.07) | −0.30 (−0.49 to −0.12) | −0.36 (−0.56 to −0.16) |
| UK GDP after 2 years, % | −0.15 (−0.28 to −0.04) | −0.12 (−0.29 to 0.03) | −0.14 (−0.32 to 0.04) |
| UK GDP after 5 years, % | −0.16 (−0.30 to −0.03) | −0.12 (−0.29 to 0.04) | −0.11 (−0.30 to 0.08) |

At two years the CPI response is 53% larger under B and 93% larger under C. Bank
Rate rises 9% and 16% less on impact. Under B and C the 68% band for UK GDP
includes zero from one year on; under A it does not.

Per point-quarter: the median response over the median cumulative rise in Bank
Rate up to that quarter (one point-quarter is Bank Rate 1 point higher for one
quarter).

| | A | B | C |
|---|---|---|---|
| UK CPI after 2 / 5 years, % | −0.20 / −0.13 | −0.31 / −0.24 | −0.44 / −0.37 |
| UK GDP after 2 / 5 years, % | −0.18 / −0.10 | −0.16 / −0.10 | −0.19 / −0.11 |

Draw by draw this measure is unstable. By five years the cumulative rise in Bank
Rate is zero or negative on 11% (A), 21% (B) and 29% (C) of the posterior weight,
and the 68% range for CPI under B and C then includes zero.

Per 100bp on impact, in percent of the level. First the ratio of medians, which
is how the published figures are scaled; in brackets the 68% range of the ratio
taken draw by draw:

| | A | B | C |
|---|---|---|---|
| UK CPI after 2 years | −1.84 (−6.1 to −0.6) | −3.08 (−8.8 to −1.2) | −4.24 (−11.1 to −1.9) |
| UK CPI after 5 years | −2.33 (−6.7 to −0.8) | −3.70 (−9.4 to −1.5) | −4.81 (−11.6 to −2.2) |
| UK GDP after 2 years | −1.64 (−5.6 to −0.4) | −1.52 (−6.0 to 0.3) | −1.84 (−7.8 to 0.5) |
| UK GDP after 5 years | −1.78 (−5.8 to −0.3) | −1.53 (−6.1 to 0.5) | −1.49 (−7.1 to 1.1) |

**Against outside figures.** The paper's own medians, read off its Figure 3 and
scaled the same way, give about −4.3% and −5.2% for UK CPI after two and five
years. So the correction moves the policy shock towards the paper. It also moves
it further from the Bank's 1999 illustration: inflation 0.2 to 0.4 points lower
after Bank Rate is 1 point higher for a year. That is a different experiment, so
the comparison is loose. **Neither is a reason for the change.**

**Held-out forecasts.** The committed coverage and rolling evaluations, with only
the prior changed: 50 origins, 1 to 8 quarters ahead, averages over 16 seeds.
Prior A at the committed seed reproduces the committed figures.

| | A | B | C |
|---|---|---|---|
| 90% coverage, raw | 0.765 | 0.779 | 0.783 |
| 68% coverage, raw | 0.616 | 0.619 | 0.604 |
| 90% coverage, raw, year on year | 0.771 | 0.787 | 0.792 |
| 90% coverage, split sample | 0.826 | 0.843 | 0.846 |
| Width of the 90% band against A | 1.00 | 1.10 | 1.20 |
| RMSE below the random walk with drift, of 64 | 47 | 35 | 18 |
| of which significant (q below 0.05) | 0 | 0 | 0 |

CRPS ratios, below 1 is better. Brackets are 90% ranges from resampling blocks of
12 origins. There are only about four such blocks, so read them as rough.

| CRPS | B against A | C against A | C against B |
|---|---|---|---|
| World GDP | 1.05 (1.01 to 1.14) | 1.20 (1.07 to 1.42) | 1.14 (1.05 to 1.26) |
| World CPI | 0.98 (0.92 to 1.10) | 1.00 (0.89 to 1.17) | 1.02 (0.97 to 1.08) |
| Oil price | 1.02 (0.97 to 1.06) | 1.05 (0.97 to 1.10) | 1.02 (1.00 to 1.04) |
| Bank Rate | 1.14 (1.08 to 1.42) | 1.34 (1.19 to 1.88) | 1.18 (1.08 to 1.38) |
| Exchange rate | 1.06 (1.00 to 1.18) | 1.17 (0.98 to 1.61) | 1.11 (0.98 to 1.37) |
| UK CPI | 0.93 (0.89 to 0.97) | 0.92 (0.87 to 0.96) | 1.00 (0.97 to 1.00) |
| CPI energy | 1.02 (0.97 to 1.04) | 1.03 (0.96 to 1.06) | 1.01 (0.98 to 1.02) |
| UK GDP | 1.00 (0.98 to 1.07) | 1.04 (0.99 to 1.17) | 1.04 (1.00 to 1.11) |
| **Average** | **1.02 (1.01 to 1.08)** | **1.09 (1.06 to 1.18)** | **1.065 (1.03 to 1.11)** |

**One origin matters a lot.** Forecasts made in 2020Q2, at the trough, carry much
of each gap. The directions hold whichever single origin is left out, but the
sizes shrink:

| Average CRPS | All 50 origins | Without 2020Q2 |
|---|---|---|
| B against A | 1.024 | 1.009 |
| C against A | 1.094 | 1.043 |
| C against B | 1.065 | 1.032 |

C's λ was chosen on data to 2025Q1, so it has seen most of the outturns it is
scored on. That helps C, and it still loses to B.

**One prior for both uses.** The published model already has two priors. The
structural runs set θ = 1 (the dummy-initial-observation prior); the forecast,
coverage, rolling and hosted runs leave it off. So "changing only the structural
run would leave two priors" is a weak objection. The held-out runs were repeated
with θ = 1. It makes no visible difference: average CRPS against A is 1.00 for A,
1.02 for B and 1.09 for C, and no verdict changes. One prior could serve both.

**The six evaluation verdicts**

| Check | A | B | C |
|---|---|---|---|
| RMSE against a random walk (32 of 64 needed) | Fail, 0 | Fail, 0 | Fail, 0 |
| 90% coverage, raw | Fail, 0.766 | Fail, 0.781 | Fail, 0.782 |
| 68% coverage, raw | Pass, 0.617 | Pass, 0.621 | Pass, 0.605 |
| 90% coverage, split sample | Pass, 0.825 | Pass, 0.843 | Pass, 0.848 |
| Global share of UK GDP, 40% ± 5 points | Pass, 37.7% | **Fail, 34.1%** | **Fail, 33.6%** |
| Global share of UK CPI, 50% ± 5 points | Pass, 52.2% | Pass, 51.3% | Pass, 50.8% |

Values are at the committed seeds. The verdicts are the same whether the prior
changes everywhere or in the structural run only; in the second case the first
four rows keep A's values. The UK GDP failure under B is narrow: the average over
seeds is 34.9%, and 103 of 256 seeds pass. Under C 17 pass, and under A 253.

**For correcting the decay.** It is the prior the paper says it follows. The
marginal likelihood rises by 47.5 with λ untouched.

**Against.** The strongest argument is that today's prior forecasts slightly
better on held-out data, and passes one more check. The gain is small and the
prior is not the one we say we use. The paper gives no value for λ and no word
on how it was set, so neither 0.2 nor 0.42 can be called its setting.

**Recommendation: B, for both uses, with the scales left as they are.** It rests
on the held-out forecasts of B against C. C is worse on average CRPS (6.5%, or 3.2%
without 2020Q2), worse on seven of eight variables, and has a lower RMSE than the
random walk on 18 of 64 forecasts against 35. λ = 0.2 is also the value the cited
method starts from (the mode of its prior on λ, p. 13). The optimum is less firm
than it looks: it is 0.35 on data to 2011Q4, 0.30 to 2019Q4 and 0.42 to 2025Q1.
D (below) is not an error fix and forecasts worse than B.

**Should the scales also leave out the Covid quarters? (prior D)**

Each variable's scale is the residual standard deviation of an AR(1) on the whole
sample, Covid quarters included. That raises it to 1.28 from 0.47 for world GDP
and to 2.52 from 0.55 for UK GDP. D is B with the scales estimated without 2020Q1
to 2021Q2, the quarters that already have dummies.

| | B | D |
|---|---|---|
| Log marginal likelihood | −1717.8 | −1711.0 |
| Accepted draws / effective sample size | 607 / 238 | 725 / 298 |
| UK GDP, global / domestic share | 34.9% / 41.1% | 37.7% (23 to 52) / 39.5% (20 to 57) |
| UK CPI, global / domestic share | 51.1% / 26.4% | 49.1% (33 to 64) / 29.0% (15 to 42) |
| Paper medians inside our 68% / 90% set | 96% / 100% | 93% / 99% |
| One s.d.: Bank Rate, bp, impact / 1 / 2 / 5 years | 8.2 / 9.8 / 6.5 / 2.7 | 8.2 / 7.0 / 3.4 / 1.6 |
| One s.d.: UK CPI after 2 / 5 years, % | −0.25 / −0.30 | −0.30 (−0.44 to −0.16) / −0.34 (−0.50 to −0.16) |
| One s.d.: UK GDP after 2 / 5 years, % | −0.12 / −0.12 | −0.13 (−0.30 to 0.02) / −0.12 (−0.28 to 0.05) |
| Per point-quarter: UK CPI after 2 / 5 years, % | −0.31 / −0.24 | −0.51 / −0.39 |
| Per 100bp: UK CPI after 2 / 5 years, % | −3.08 / −3.70 | −3.73 / −4.11 |
| Per 100bp: UK GDP after 2 / 5 years, % | −1.52 / −1.53 | −1.57 / −1.43 |
| 90% / 68% coverage, raw | 0.779 / 0.619 | 0.782 / 0.611 |
| 90% coverage, split sample | 0.843 | 0.846 |
| RMSE below the random walk with drift, of 64 | 35, none significant | 18, none significant |
| Average CRPS against A | 1.02 | 1.12 (1.04 to 1.29) |

The same 256 and 16 seeds; brackets are 68% bands, and a 90% range for CRPS.

- **Forecasts: D is 9% worse than B** on average CRPS (range 0% to 20%): Bank
  Rate 32%, world GDP 19%, the exchange rate 17%, UK GDP 6%. UK CPI is level.
  **Most of this is one origin, 2020Q2.** Without it D is 1.6% worse. Before
  2020 the two priors are the same.
  With θ = 1 the average is the same.
- **Verdicts: D gives the same six as A.** The global share of UK GDP passes, in
  all 256 seeds (38.2% at the published seed). That is not a reason to choose it:
  picking a prior to pass a held-out check would spoil the check.

**D is a preference, not a correction.** What the sources do:

- **Giannone, Lenza and Primiceri** (written before Covid) estimate the scales as
  hyperparameters (pp. 11 and 13), so they have no rule for these quarters.
- **Brignone and Piffer** use the pandemic prior of Cascaldi-Garcia (2022) (p. 10,
  PDF page 12). They do not say how the scales treat the Covid quarters.
- **Cascaldi-Garcia** (IFDP 1352, PDF page 7) says the scales "can be calibrated"
  from univariate autoregressions with p lags, and does not mention the Covid
  quarters. His published code (`pandemicpriors.m`) runs them on the whole sample
  with no dummies. So A, B and C treat Covid as the method the paper cites does,
  apart from using one lag where he uses p.

The choice is ours, because the paper is silent. There is a sensible argument for
D: the dummies remove those quarters from the model, so they should not set its
scales.

**Are the marginal likelihoods comparable?** Yes. A, B, C and D are proper priors
on the same data, with the same loose prior on the constant and the dummies, so
the difference is an ordinary log Bayes factor. It says D fits better than B by
6.8. One caution: every version takes its scales from the data it is scored on,
so the levels are flattered, and the comparison of B with D is less clean than
that of A with B, which share their scales. The marginal likelihood and the
held-out forecasts point opposite ways here. Estimating the scales, as the cited
method does, was not measured. Neither was D at its own optimum, λ = 0.32, where
the gain over λ = 0.2 is 8.7.

**What changing would involve.** `bvar.py` is in every `code_version` hash, so
every committed result would be regenerated, and macro would need a new pin.

Runs: GitHub Actions runs 51668815880 (A, B, C) and 51672090503 (D); `scripts/run_prior_tightness_evidence.py`.

**Decision needed.** Keep A, or move to B, C or D; and whether the change covers
the forecasts as well as the structural run.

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
`results/global_share_seeds.md`, on the full-quarter world CPI data:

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

**What explains the gap.** The same run with one setting changed at a time
(10,000 draws, seed 20260812; GitHub Actions run 45517819776, macOS leg;
`scripts/run_irf_reference.py --est-end 2023Q2`, `--lam 1.04`, `--lags 2`,
each with `--out-json` and `--out-md` pointing away from `results/`):

| Run | Accepted / ESS | Paper median inside 68% / 90% set | Same sign | Distance between medians, median / mean panel | Impact ratio (median) | MP → Bank Rate, h0 / h20 (bp) | MP → UK CPI, h20 (%) | World supply → UK GDP, h20 (%) |
|---|---|---|---|---|---|---|---|---|
| Paper (read from the figures) | 10,000 accepted | | | | | 8.1 / 0.8 | −0.42 | 0.13 |
| Published: to 2025Q1, λ 0.2, 4 lags | 731 / 333 | 76% / 93% | 84% | 33% / 46% | 1.21 | 9.1 / 5.0 | −0.20 | −0.11 |
| Sample to 2023Q2 (the paper's) | 709 / 349 | 80% / 95% | 83% | 36% / 45% | 1.25 | 9.3 / 5.2 | −0.18 | −0.10 |
| λ = 1.04 (marginal-likelihood optimum) | 607 / 251 | 98% / 100% | 90% | 25% / 35% | 1.05 | 6.5 / 1.1 | −0.35 | 0.01 |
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

**Decision needed (replaced by the entry of 24 December 2026 on the lag decay;
the optimum quoted here is for the wrong decay).** Whether to move the published
replication, and the forecasts built on the same prior, from λ = 0.2 to the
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
