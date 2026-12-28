# Decision note: why the 90% bands under-cover (#12)

Written 10 November 2026 on 49 origins; refreshed 15 November 2026 on main's 50 origins (2012Q1–2024Q2, data to 2026Q2), after #30 (Cholesky shock factor, 1,000 draws per origin); refreshed again 18 November 2026 on the seasonally adjusted world CPI proxy (#34). The #34 refresh changed no verdict. The pooled coverage figures moved by under 0.01; the largest single move is world CPI coverage in 2014Q3–2016Q4 (0.59 to 0.43). The 15 November values are listed at the end. Nothing here changes the model or any published number.

**Checked again 24 December 2026** on world CPI rebuilt from full quarters. On the published specification, scored in levels, every one of the 3,200 cells is on the same side of its 90% band as before, and of its 68% band, so every count below stands. The scaled coverage and the bootstrap intervals are also unchanged at the printed precision (`results/coverage_evaluation.json`, `results/evaluation.json`).

**Refreshed 25 December 2026** after the lag decay of the prior was corrected (issue #57, `docs/decisions.md`). The verdict and the recommendation do not change. The bands are about 10% wider, the raw 90% band covers 0.781 in place of 0.766, and the held-out Gaussian-k band 0.843 in place of 0.825. The previous values are listed at the end.

**Refreshed 27 December 2026** on data to 2026Q3, which adds one origin (51 in all). The verdict and the recommendation do not change, and no figure below moves by more than 0.01 except where one more target quarter enters. The previous values are listed at the end.

## Verdict

1. **The shortfall is mostly forecast medians missing in three episodes. It is not tail shape.** 89% of the 90% band's misses fall in three windows of target quarters, and inside each window the misses are on one side: 2014Q3–2016Q4 (95% below the band), 2020Q1–2021Q2 (85% below) and 2021Q3–2023Q4 (92% above). Outside those windows the raw 90% band covers 0.950.
2. **The raw shortfall is real.** Raw coverage is 0.786 with a block-bootstrap 95% interval of 0.66–0.87, which excludes 0.90.
3. **The shortfall after rescaling is too small for this evaluation to measure.** The held-out Gaussian-k coverage of 0.848 has a 95% interval of 0.72–0.95, which includes 0.90. Per-origin coverage has a lag-1 autocorrelation of 0.79, so the 51 origins carry only a handful of independent observations.

**Recommendation:** keep the published specification (Covid dummies, Gaussian k) and label the 90% fan with the measured coverage and its interval. Do not adopt LP scaling or either SV model as the default.

## Evidence

All figures are for the published specification (six Covid dummies), 51 origins 2012Q1–2024Q3, 8 horizons, 8 variables: 3,264 scored cells and 700 misses of the 90% band. `scripts/band_decision_tables.py` computes every number in this section and in the table under Explanation C from a `--dump-record` file (see Reproduce). The run reproduces the committed `results/coverage_evaluation.json` exactly. Since #30 the shock factor is Cholesky, so the same cells come out on every machine tested (two Linux and two macOS runners).

### Where the misses are

| Target quarters | Cells | 90% coverage | Share of all misses | Above / below band |
|---|---|---|---|---|
| 2012Q2–2014Q2 | 352 | 0.935 | 3% | 5 / 18 |
| 2014Q3–2016Q4 (oil price fall, low inflation) | 640 | 0.631 | 34% | 12 / 224 |
| 2017Q1–2019Q4 | 768 | 0.970 | 3% | 2 / 21 |
| 2020Q1–2021Q2 (Covid) | 384 | 0.656 | 19% | 20 / 112 |
| 2021Q3–2023Q4 (inflation) | 640 | 0.606 | 36% | 233 / 19 |
| 2024Q1–2026Q3 | 480 | 0.929 | 5% | 15 / 19 |
| **All** | 3,264 | **0.786** | 100% | 287 / 413 |

- Dropping only the 2022 target quarters lifts coverage to 0.808. Dropping 2021Q3–2023Q4 gives 0.829. So 2022 is the largest single episode but not the whole gap.
- 90% coverage in the inflation window by variable: cpi_energy 0.24, world_cpi 0.35, cpisa 0.36, bank_rate 0.57. All 137 misses of world_cpi, cpisa and bank_rate there are above the band.
- In 2014Q3–2016Q4: world_cpi 0.31, cpisa 0.36, cpi_energy 0.36, oil_price 0.44.
- In the Covid window: uk_gdp 0.04, world_gdp 0.23.
- The three CPI series (world_cpi, cpisa, cpi_energy) account for 56% of all misses; they cover 0.677 against 0.850 for the other five variables.
- A miss at one origin is followed by a miss at the next origin (same variable and horizon) 69% of the time, against a 21% unconditional miss rate.

### Explanation A: tail shape or volatility

This predicts a 68% band near nominal with a short 90% band, misses on both sides, heavy-tailed standardised errors, and a fix from stochastic volatility.

- **Against.** The 68% band is also short (0.625).
- **Against.** *(49-origin figures, not recomputed.)* Outside the Covid and inflation windows, errors scaled by the band width have kurtosis of 2.3–3.7 for seven variables (Bank Rate, at the lower bound, is 19.3). After removing each variable's mean and scale there, the bands cover 0.910 at 90% and 0.697 at 68%, which is what a Gaussian shape gives.
- **Against.** The pooled PIT has too much mass in both tails (0.088 above the 95th percentile, 0.126 below the 5th), which looks like fat tails. It is the sum of two opposite one-sided episodes. *(49-origin figures from the SV branch, not recomputed.)* Common SV with a random walk cut the upper share to 0.034, but the lower share stayed at 0.108, and it stayed between 0.108 and 0.131 in every specification in `common_sv_evaluation.json` and `variable_sv_evaluation.json`. Bands 2.3 times wider did not reach those misses. Those two files are not on main: the SV code was backed out in 364d407 and they survive at commit 227e4c1.
- **For.** Covid GDP is a volatility event: *(49-origin figures)* errors are 6.8 (world) and 11.7 (UK) band-implied standard deviations wide. That is 19% of the misses, and the published model already treats those quarters with dummies.

### Explanation B: the median is wrong for long stretches

This predicts both bands short, one-sided and persistent misses, and concentration in the variables whose level drifted.

- **For.** Every row of the table above.
- **For.** In the CPI series the below-band miss rate rises with horizon, from 0.12 at h1 to 0.24 at h8; the above-band rate goes from 0.08 to 0.15.
- **Caveat.** The evaluation scores cumulated levels, so one large shock produces same-side misses at later horizons and origins. One-sidedness alone does not prove a wrong conditional mean. At h1, where nothing is cumulated, misses are close to balanced (23 above, 31 below) and coverage is 0.868.
- A model with correct volatility would still miss a level that moves one way for two years; what closes the gap is a better conditional mean or wider bands everywhere. This matches the earlier finding on #12 that cpisa and cpi_energy stay at 0.76–0.77 even under common SV.

### Explanation C: the evaluation is too small

| Statistic | Estimate | Block bootstrap, 12-origin blocks | 95% interval |
|---|---|---|---|
| Raw 90% coverage, all origins | 0.786 | s.e. 0.053 | 0.66–0.87 |
| Gaussian k, rolling origin, 32–39 scored origins per cell | 0.848 | s.e. 0.059 | 0.72–0.95 |
| Raw 68% coverage, all origins | 0.625 | s.e. 0.065 | 0.49–0.74 |

- Per-origin coverage has a lag-1 autocorrelation of 0.79.
- The standard error still rises with block length (0.043, 0.051, 0.053 at 4, 8, 12 origins for the raw band), so these intervals are a lower bound on the uncertainty. The binomial standard error quoted in the results files is too small.
- *(49-origin figures, not recomputed.)* The gaps between specifications (0.767, 0.804, 0.855 raw for dummies, LP scaling and common SV) are about one standard error. They are paired comparisons on the same origins, so their own error is smaller, but the committed files hold no per-origin hits for the LP and SV runs, so it cannot be computed from them.

### Where the explanations converge

B explains where and when the bands fail, and A does not survive the one-sidedness or the PIT evidence except for Covid GDP. C limits what can be claimed: the raw band is short, but "under-covers by about 8pp after calibration" is not established, and neither is any ranking of LP against the SV variants on coverage.

## Recommended label for the 90% fan

> Central 90% band. In a 2012–2024 backtest on the level of each series, bands built this way contained the outturn 85% of the time (95% interval about 72% to 95%). Most misses came in 2014–16, 2020–21 and 2021–23, when the central forecast was off in one direction for several quarters.

- The site fan shows year-on-year growth. Since #30 the artefact also scores the bands year on year (`calibration_holdout.production_spec_yoy`): held-out Gaussian-k 90% coverage is 0.848 on that basis and on levels, so 85% is right on either basis. The label could say "year-on-year" instead of "level" once the site uses `band_scale_factors_yoy`.
- It replaces "under-covers by about 8pp", which the interval does not support.

## What happened to PRs #19–#23

All five were merged as one stack into main on 10 November (#19, merge 7e06eff). Before that merge the opt-in common and variable SV code (#22, #23) was backed out (364d407) because its no-leakage tests compared runs bit for bit and could fail with BLAS ordering. So main has:

| PR | What it is | On main | Adopted as default |
|---|---|---|---|
| #19 held-out band calibration | Evaluation | Yes (`calibration_holdout`) | Yes: it is the source of the 0.848 |
| #20 conformal recalibration | Evaluation, records a negative result | Yes (`conformal_calibration`) | No: 0.853 against 0.848 for Gaussian k on the production specification (within sampling error), with a wider 90% band and a worse CRPS |
| #21 Lenza–Primiceri Covid scaling | Opt-in model | Yes (`covid_volatility.py`, `results/covid_volatility_evaluation.json`) | No |
| #22 common SV | Opt-in model | Code and tests restored 25 Nov (see update below); evaluation file not regenerated | No |
| #23 variable-specific SV | Opt-in model | Code and tests restored 25 Nov (see update below); evaluation file not regenerated | No |

- None of the "not adopted" verdicts is a code defect. Restoring the SV code is a separate question from this note: it needs the test fix and a deterministic rerun. The #26 fix (#30) does not by itself address those test failures, which compare two runs in one process.
- **Update, 25 November 2026: the cause of the SV test failures was found and the code is restored as opt-in.** The failures were not a leak and not BLAS thread ordering. `load_data().to_numpy()` returns a Fortran-ordered array, and the tests compared it with a `.copy()`, which is C-ordered. On AVX-512 runners (AMD EPYC 9V45 and 9V74, Intel Xeon Platinum 8573C) the two layouts give BLAS results that differ in the last bit. The plain BVAR is not affected (identical over 2,000 draws on every runner tested), but the SV Gibbs samplers draw discrete mixture indicators, so a last-bit difference becomes a different chain (4e-8 after 26 sweeps, 7.18 in a band). The samplers now copy their input to C order. Before the fix the four no-leakage tests and three new layout tests failed on both EPYC 9V74 runners of run 45518951463 and passed on the four EPYC 7763 runners; after it, all pass on six runners covering EPYC 7763, 9V74, 9V45 and Xeon 8370C (run 45519782306). `common_sv.py`, `variable_sv.py`, their tests and their two evaluation scripts are back on main unchanged apart from that. Their evaluation files (`common_sv_evaluation.json`, `variable_sv_evaluation.json`, `explosive_roots_sweep.json`) are **not** restored: they were computed on the data before the world CPI adjustment (#34) and need a rerun, on GitHub Actions. The recommendation above does not change: neither SV model is the default.
- **SV results are not bit-reproducible across CPU families, so a regenerated SV file needs Monte Carlo tolerances, not exact pins.** The same short chains were run on six runners (run 45520181191). The AVX-512 machines (Xeon 8573C, Xeon 6973P, EPYC 9V45) agreed with each other to the last digit. An EPYC 7763 (AVX2) differed: the plain BVAR by 5e-8 in a sum of about 2,500 over 50 draws, common SV by 1e-8 in a sum of about 166 after 206 sweeps, and variable-specific SV by 1% of the same sum after 104 sweeps (129.14 against 130.51), which is a different chain. A longer common-SV chain would diverge in the same way. The within-process tests are unaffected. The manual `sv-runners` job in `ci.yml` reruns the SV tests on six runners and prints these digests.
- The original note recorded an unexplained difference: the published specification's raw 90% coverage was 0.7640 in `coverage_evaluation.json` and 0.7666 in three later files with the same seeds, draws and paths. That size of difference is what #26 showed between machines: the random paths went through an eigen factor whose signs depend on the LAPACK build. #30 replaced it with a Cholesky factor.

## Issue #12

Close it on this decision once the label is on the site. Two statements in its thread should be corrected when it closes: "the outer tails are fatter than any rescaling of a Gaussian band can fix" (the misses are one-sided episodes) and the fixed 8pp shortfall. The follow-up worth opening is on the conditional mean of the CPI block, since volatility work will not move the lower-tail misses.

## Reproduce

```
PYTHONPATH=src python scripts/run_coverage_evaluation.py --output /tmp/cov.json --dump-record /tmp/record.npz
PYTHONPATH=src python scripts/band_decision_tables.py /tmp/record.npz
```

The first command takes a few seconds; the second takes about a second. The tables use `prod_stretch90`, `prod_stretch68` and `prod_pit` from the record. The calibrated row uses the rolling-origin Gaussian factor from `run_coverage_evaluation._scale_factor`. The bootstrap resamples blocks of consecutive origins (10,000 replications).

## Values before the world CPI seasonal adjustment (15 November, main at c827ab8)

The 18 November refresh replaced these. Same origins, draws and seed; the only input that changed is the `world_cpi` column (#34).

| Figure | 15 November | 18 November |
|---|---|---|
| Raw 90% coverage (95% interval) | 0.773 (0.64–0.87) | 0.766 (0.63–0.86) |
| Held-out Gaussian-k 90% coverage (95% interval) | 0.827 (0.68–0.95) | 0.825 (0.67–0.95) |
| Raw 68% coverage (95% interval) | 0.622 (0.48–0.75) | 0.617 (0.48–0.74) |
| Misses of the 90% band, above / below | 728, 335 / 393 | 749, 333 / 416 |
| Share of misses in the three episodes; coverage outside them | 88%; 0.941 | 88%; 0.940 |
| world_cpi 90% coverage, 2014Q3–2016Q4 / 2021Q3–2023Q4 | 0.59 / 0.31 | 0.43 / 0.28 |
| CPI series: share of misses; coverage | 54%; 0.672 | 55%; 0.654 |
| Conformal against Gaussian k, 90% | 0.832 / 0.827 | 0.830 / 0.825 |

The largest move is world CPI in 2014Q3–2016Q4 (0.59 to 0.43): with the seasonal swing removed the world CPI bands are narrower, so the 2014–16 undershoot falls outside them more often. That strengthens verdict 1 (the misses are median misses in episodes), and the recommendation is unchanged.

## Values before the lag decay was corrected (24 December, main at dbd95f6)

The 25 December refresh replaced these. Same origins, draws, seed and data; only the prior changed (issue #57).

| Figure | 24 December | 25 December |
|---|---|---|
| Raw 90% coverage (95% interval) | 0.766 (0.63–0.86) | 0.781 (0.66–0.87) |
| Held-out Gaussian-k 90% coverage (95% interval) | 0.825 (0.67–0.95) | 0.843 (0.71–0.95) |
| Raw 68% coverage (95% interval) | 0.617 (0.48–0.74) | 0.621 (0.49–0.74) |
| Misses of the 90% band, above / below | 749, 333 / 416 | 701, 288 / 413 |
| Share of misses in the three episodes; coverage outside them | 88%; 0.940 | 89%; 0.948 |
| CPI series: share of misses; coverage | 55%; 0.654 | 56%; 0.671 |
| Conformal against Gaussian k, 90% | 0.830 / 0.825 | 0.849 / 0.843 |
| Conformal against Gaussian k, 68% | 0.670 / 0.694 | 0.708 / 0.689 |

At 68% the conformal band now covers more than the Gaussian-k band. It is still further from 0.68 (0.708 against 0.689), so it is still not an improvement.

## Values before the 2026Q3 data (25 December, main at 034044e)

The 27 December refresh replaced these. Same draws, seed and prior; the data end one quarter later and history is slightly revised.

| Figure | 25 December, 50 origins | 27 December, 51 origins |
|---|---|---|
| Raw 90% coverage (95% interval) | 0.781 (0.66–0.87) | 0.786 (0.66–0.87) |
| Held-out Gaussian-k 90% coverage (95% interval) | 0.843 (0.71–0.95) | 0.848 (0.72–0.95) |
| Raw 68% coverage (95% interval) | 0.621 (0.49–0.74) | 0.625 (0.49–0.74) |
| Misses of the 90% band, above / below | 701, 288 / 413 | 700, 287 / 413 |
| Share of misses in the three episodes; coverage outside them | 89%; 0.948 | 89%; 0.950 |
| CPI series: share of misses; coverage | 56%; 0.671 | 56%; 0.677 |
| Conformal against Gaussian k, 90% | 0.849 / 0.843 | 0.853 / 0.848 |
| Conformal against Gaussian k, 68% | 0.708 / 0.689 | 0.716 / 0.697 |

At 68% the conformal band now covers 0.716, further from 0.68 than the Gaussian-k band's 0.697, so it is still not an improvement.
