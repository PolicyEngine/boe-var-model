# This model's forecast vs the Bank of England and the OBR

Written 22 September 2026 against the 2026Q1 data vintage; updated
6 Nov (2026Q2 data), 16 Nov (unemployment bands), 17 Nov (world CPI
seasonal adjustment), 24 Dec 2026 (importance weights, then world CPI on full
quarters), 25 Dec 2026 (lag decay of the prior) and 27 Dec 2026 (2026Q3 data). **The current numbers are in the next section.** Every
later section records an earlier run and is kept for the history of the
comparison; where its SVAR numbers differ from the current table, the
current table holds. The BoE and OBR columns in the older sections are the
July 2026 MPR and the March 2026 EFO. The November 2026 MPR comparison
(19 Nov 2026) is a later section.

## Current run (27 December 2026, data to 2026Q3)

`scripts/run_external_comparison.py` at its defaults (seed 20260812, 6,000
draws, 5 paths per draw), data to 2026Q3, coefficients estimated to 2025Q3.
Production sample: 312 accepted draws, ESS 122.2. Simple four-quarter rates.
The table now uses fourth quarters, as the Bank's does.

| Quarter | CPI median | CPI 68% | GDP median | GDP 68% | Bank Rate | Unemployment (68% / 90%) | Energy pp |
|---|---|---|---|---|---|---|---|
| 2026Q4 | 3.76 | 3.32-4.18 | 2.15 | 1.66-2.56 | 3.79 | 4.51 (4.33-4.68 / 4.23-4.80) | 0.83 |
| 2027Q4 | 3.54 | 2.09-4.80 | 1.00 | -0.35-2.30 | 3.78 | 4.51 (3.98-5.02 / 3.60-5.39) | 0.04 |
| 2028Q4 | 2.92 | 1.25-4.55 | 1.35 | -0.06-2.73 | 3.56 | 4.57 (3.84-5.31 / 3.35-5.90) | 0.08 |
| 2029Q4 | 2.99 | 1.32-4.64 | 1.65 | 0.11-3.01 | 3.45 | 4.57 (3.58-5.63 / 2.96-6.23) | 0.05 |

| Bank of England, November 2026 | 2026Q4 | 2027Q4 | 2028Q4 | 2029Q4 |
|---|---|---|---|---|
| CPI | 3.8 | 4.0 | 2.0 | 1.8 |
| GDP | 2.2 | 1.0 | 1.4 | 1.6 |
| Unemployment | 4.8 | 5.0 | 5.1 | 5.0 |
| Bank Rate (market curve) | 3.9 | 4.9 | 4.9 | 4.7 |

- **Every Bank central figure for CPI and GDP is inside our 68% band.** So is
  unemployment, except in 2026Q4: the Bank's 4.8 is above the 68% band and at
  the edge of the 90% band. The Bank's forecast was made before the 2026Q3
  outturn of 4.6 was published.
- **What moved.** Against the run below, CPI in 2026Q4 is 0.21pp higher and
  unemployment 0.3 to 0.4 points lower in every year, because it starts from
  4.6 in 2026Q3 where the model had expected 4.87. The other CPI and GDP
  medians move by up to 0.18pp.
- **Data or sample end?** Keeping the sample end at 2025Q1 on the new data gives
  CPI 3.77 / 3.31 / 2.84 / 2.89 and GDP 2.15 / 1.13 / 1.43 / 1.72. So the first
  year is the data, and from 2027 the two-quarter longer sample moves CPI by
  0.08 to 0.23pp and GDP by 0.07 to 0.13pp. One run, so simulation noise of
  about 0.1pp per median is included in both.
- **Bank Rate: treat this path with caution.** Beyond one quarter the model
  forecasts it worse than no change (RMSE 1.15 and 1.07 times a random walk's at
  four and eight quarters, `results/rolling_evaluation.json`, `production_spec`).
- Pre-Covid sample (1992Q1-2019Q4; 394 accepted, ESS 151.0): CPI medians
  3.40 / 1.98 / 1.91 / 1.99, GDP 1.93 / 0.59 / 1.27 / 1.54.
- Largest companion eigenvalue 1.004 [1.002, 1.010]: no finite mean, so the
  medium-term CPI path carries recent inflation forward (2023Q4-2026Q3
  realised 3.12% annualised) rather than returning to 2%.

## Earlier run (25 December 2026, lag decay of the prior corrected)

`scripts/run_external_comparison.py` at its defaults (seed 20260812, 6,000
draws, 5 paths per draw), data to 2026Q2, coefficients estimated to 2025Q1.
The prior standard deviation now falls as one over the lag (issue #57,
`docs/decisions.md`). Production sample: 356 accepted draws, ESS 139.2. Simple
four-quarter rates.

| Quarter | CPI median | CPI 68% | GDP median | GDP 68% | Bank Rate | Unemployment (68% / 90%) | Energy pp |
|---|---|---|---|---|---|---|---|
| 2026Q3 | 2.97 | 2.56-3.38 | 1.69 | 1.17-2.21 | 3.83 | 4.87 (4.68-5.03 / 4.59-5.14) | 0.73 |
| 2027Q3 | 3.62 | 2.01-5.04 | 0.98 | -0.20-2.27 | 3.78 | 4.83 (4.33-5.34 / 3.96-5.67) | 0.17 |
| 2028Q3 | 2.96 | 1.27-4.67 | 1.09 | -0.36-2.52 | 3.38 | 4.91 (4.15-5.70 / 3.63-6.19) | 0.00 |
| 2029Q3 | 2.77 | 1.17-4.59 | 1.43 | 0.02-2.93 | 3.15 | 4.92 (3.97-5.94 / 3.25-6.59) | 0.08 |

- **Bank Rate: treat this path with caution.** On held-out data the corrected
  model forecasts Bank Rate worse than no change beyond one quarter: its RMSE is
  0.99, 1.16 and 1.07 times a random walk's at one, four and eight quarters. On
  the old prior it was 0.87, 0.99 and 0.99 (`results/rolling_evaluation.json`,
  `production_spec`).
- **What changed from the run below:** the prior only. The largest move is
  Bank Rate, 0.57pp lower in 2028Q3 and 0.79pp lower in 2029Q3. CPI is 0.17pp
  higher in 2027Q3 and 0.40pp lower in 2029Q3. The 68% bands are wider from
  2027 on.
- **Averaged over 256 seeds**, which removes the noise, the correction lowers
  Bank Rate by 0.37pp in 2028Q3 and 0.61pp in 2029Q3, raises CPI by 0.29pp in
  2027Q3 and lowers it by 0.25pp in 2029Q3
  (`results/data_vintage_comparison.md` before and after issue #57).
- **Noise in any one run:** the standard deviation across seeds is about
  0.02pp in 2026Q3 and 0.07 to 0.11pp from 2027Q3 for the CPI and GDP medians,
  up to 0.13pp for Bank Rate and up to 0.12pp for the 68% edges.
- The Q4 medians for 2026 / 2027 / 2028 / 2029 are CPI 3.55 / 3.39 / 2.90 /
  2.84, GDP 2.02 / 0.96 / 1.19 / 1.47 and unemployment 4.83 / 4.85 / 4.92 /
  4.91. Every BoE November central figure for CPI, GDP and unemployment is
  still inside the 68% band.
- Pre-Covid sample (1992Q1-2019Q4; 392 accepted, ESS 150.3): CPI medians
  2.74 / 2.20 / 1.96 / 1.98, GDP 1.54 / 0.44 / 1.04 / 1.43.
- Monetary-policy shock: Bank Rate +0.095pp on impact. Scaled to 35bp of
  extra tightening, the CPI response is -0.21 to -0.10pp on year-on-year CPI
  at h8-h13.
- Largest companion eigenvalue 1.004 [1.002, 1.010]: no finite mean, so the
  medium-term CPI path carries recent inflation forward (2023Q4-2026Q2
  realised 2.96% annualised) rather than returning to 2%.

## Earlier run (24 December 2026, world CPI on full quarters), before the lag decay was corrected

`scripts/run_external_comparison.py` at its defaults (seed 20260812, 6,000
draws, 5 paths per draw), data to 2026Q2, coefficients estimated to 2025Q1.
World CPI is rebuilt from full quarters only (`data/README.md`). Production
sample: 431 accepted draws, ESS 181.0. Simple four-quarter rates.

| Quarter | CPI median | CPI 68% | GDP median | GDP 68% | Bank Rate | Unemployment (68% / 90%) | Energy pp |
|---|---|---|---|---|---|---|---|
| 2026Q3 | 2.92 | 2.47-3.41 | 1.60 | 1.02-2.13 | 3.82 | 4.87 (4.69-5.04 / 4.59-5.14) | 0.67 |
| 2027Q3 | 3.45 | 2.12-4.90 | 1.15 | -0.03-2.26 | 3.87 | 4.84 (4.33-5.36 / 3.98-5.70) | 0.10 |
| 2028Q3 | 3.13 | 1.78-4.58 | 1.27 | 0.02-2.62 | 3.95 | 4.88 (4.17-5.60 / 3.62-6.09) | 0.07 |
| 2029Q3 | 3.17 | 1.65-4.54 | 1.20 | 0.00-2.59 | 3.94 | 4.91 (4.01-5.88 / 3.32-6.46) | 0.04 |

- **What changed from the run below:** the `world_cpi` column. The accepted
  draws differ, so the table moves by up to 0.14pp (GDP 2029Q3) on medians.
  That is simulation noise. Over 256 seeds on both datasets the mean change
  is 0.01pp or less for every CPI, GDP, Bank Rate and unemployment median and
  under 0.02pp for every 68% band edge. None is clear of noise
  (`results/data_vintage_comparison.md`, since rerun on the corrected prior:
  still none is clear of noise, and medians change by up to 0.02pp).
- **Noise in any one run:** the standard deviation across seeds is about
  0.02pp in 2026Q3 and 0.06 to 0.08pp from 2027 for the CPI and GDP medians,
  and up to 0.10pp for the 68% edges.
- The Q4 medians for 2026 / 2027 / 2028 / 2029 are CPI 3.47 / 3.32 / 3.18 /
  3.20, GDP 1.89 / 1.16 / 1.24 / 1.25 and unemployment 4.84 / 4.85 / 4.89 /
  4.92. Every BoE November central figure for CPI, GDP and unemployment is
  still inside the 68% band.
- Pre-Covid sample (1992Q1-2019Q4; 417 accepted, ESS 173.2): CPI medians
  2.64 / 2.24 / 2.09 / 2.09, GDP 1.55 / 0.95 / 1.04 / 1.28.
- Monetary-policy shock: Bank Rate +0.094pp on impact. Scaled to 35bp of
  extra tightening, the CPI response is -0.10 to -0.06pp on year-on-year CPI
  at h8-h13.
- Largest companion eigenvalue 1.004 [1.002, 1.009]: no finite mean, so the
  medium-term CPI path carries recent inflation forward (2023Q4-2026Q2
  realised 2.96% annualised) rather than returning to 2%.

## Earlier run (24 December 2026), before world CPI used full quarters only

`scripts/run_external_comparison.py` at its defaults (seed 20260812, 6,000
draws, 5 paths per draw), data to 2026Q2, coefficients estimated to 2025Q1,
world CPI seasonally adjusted (`data/README.md`). Production sample: 413
accepted draws, ESS 168.5. Simple four-quarter rates. Seed-to-seed noise in
these medians is about 0.1pp (0.08pp as a standard deviation over 64 seeds,
`docs/methodology.md`; CPI 2027Q3 ranged 3.24-3.44 across three seeds
on the same data), so moves smaller than that against earlier runs are noise.

| Quarter | CPI median | CPI 68% | GDP median | GDP 68% | Bank Rate | Unemployment (68% / 90%) | Energy pp |
|---|---|---|---|---|---|---|---|
| 2026Q3 | 2.94 | 2.47-3.43 | 1.61 | 1.06-2.12 | 3.86 | 4.87 (4.68-5.05 / 4.58-5.18) | 0.67 |
| 2027Q3 | 3.48 | 2.07-4.83 | 1.08 | -0.14-2.26 | 3.91 | 4.85 (4.35-5.36 / 4.01-5.74) | 0.12 |
| 2028Q3 | 3.05 | 1.74-4.57 | 1.27 | 0.05-2.52 | 3.99 | 4.91 (4.15-5.63 / 3.67-6.18) | 0.04 |
| 2029Q3 | 3.10 | 1.58-4.71 | 1.34 | 0.08-2.71 | 3.99 | 4.91 (3.95-5.81 / 3.46-6.42) | 0.03 |

- **What changed from 17 November:** only the importance weights
  (`docs/decisions.md`, 24 December 2026). The draws and the simulated paths
  are the same. No CPI or GDP median in this table moves by more than 0.04pp,
  and no 68% band edge by more than 0.06pp.
- Pre-Covid sample (1992Q1-2019Q4; 401 accepted, ESS 189.4): CPI medians
  2.65 / 2.20 / 2.10 / 2.04, GDP 1.54 / 0.99 / 1.04 / 1.36.
- Unemployment bands include the satellite's residual and coefficient
  uncertainty; only 2026Q3 is inside the validated four-quarter horizon (see
  the 16 Nov paragraph below for coverage).
- Monetary-policy shock: Bank Rate +0.096pp on impact. Scaled to 35bp of
  extra tightening, the CPI response is -0.07 to -0.04pp on year-on-year CPI
  at h8-h13. So the roughly 35bp of tightening the SVAR's rate path lacks
  against the MPR's market curve explains only about 0.04-0.07pp of its
  higher CPI path.
- Largest companion eigenvalue 1.004 [1.002, 1.009]: no finite mean, so the
  medium-term CPI path carries recent inflation forward (2023Q4-2026Q2
  realised 2.96% annualised) rather than returning to 2%.

## Earlier run (17 November 2026), before the weight correction

`scripts/run_external_comparison.py` at its defaults (seed 20260812, 6,000
draws, 5 paths per draw), data to 2026Q2, coefficients estimated to 2025Q1,
world CPI seasonally adjusted (`data/README.md`). Production sample: 413
accepted draws, ESS 194.5. Simple four-quarter rates. Seed-to-seed noise in
these medians is about 0.1pp (CPI 2027Q3 ranged 3.24-3.44 across three seeds
on the same data), so moves smaller than that against earlier runs are noise.

| Quarter | CPI median | CPI 68% | GDP median | GDP 68% | Bank Rate | Unemployment (68% / 90%) | Energy pp |
|---|---|---|---|---|---|---|---|
| 2026Q3 | 2.95 | 2.49-3.42 | 1.60 | 1.05-2.12 | 3.85 | 4.87 (4.69-5.05 / 4.59-5.18) | 0.67 |
| 2027Q3 | 3.50 | 2.08-4.84 | 1.08 | -0.16-2.27 | 3.92 | 4.85 (4.34-5.36 / 4.01-5.73) | 0.13 |
| 2028Q3 | 3.09 | 1.74-4.61 | 1.23 | 0.04-2.49 | 3.98 | 4.91 (4.15-5.64 / 3.65-6.18) | 0.03 |
| 2029Q3 | 3.10 | 1.64-4.69 | 1.34 | 0.07-2.70 | 3.98 | 4.92 (3.95-5.81 / 3.44-6.47) | 0.03 |

- Pre-Covid sample (1992Q1-2019Q4; 401 accepted, ESS 207.2): CPI medians
  2.65 / 2.20 / 2.10 / 2.05, GDP 1.52 / 0.99 / 1.04 / 1.32.
- Unemployment bands include the satellite's residual and coefficient
  uncertainty; only 2026Q3 is inside the validated four-quarter horizon (see
  the 16 Nov paragraph below for coverage).
- Monetary-policy shock: Bank Rate +0.099pp on impact. Scaled to 35bp of
  extra tightening, the CPI response is -0.07 to -0.05pp on year-on-year CPI
  at h8-h13. So the roughly 35bp of tightening the SVAR's rate path lacks
  against the MPR's market curve explains only about 0.05-0.07pp of its
  higher CPI path.
- Largest companion eigenvalue 1.004 [1.002, 1.009]: no finite mean, so the
  medium-term CPI path carries recent inflation forward (2023Q4-2026Q2
  realised 2.96% annualised) rather than returning to 2%.

Everything on this model's side is regenerated by
`scripts/run_external_comparison.py` (production sample, pre-Covid sample, and
the monetary-policy IRF scaling). The BoE and OBR columns are published numbers,
transcribed with their source table below. Monte Carlo noise: the production run
here accepted 449 draws at ESS 211, the pre-Covid run 296 at ESS 167.

**Basis note (6 Nov 2026).** All SVAR rates in this document are now simple
four-quarter rates, 100*(P_t/P_{t-4}-1), the basis the BoE and the OBR publish.
The 22 September version compared the model's four-quarter LOG difference with
those simple rates, which understated every SVAR CPI/GDP figure by about
x^2/200 (0.03-0.05pp on CPI near 3%). The regenerated run reproduces the
September log-basis medians exactly (449 accepted, ESS 210.9), so every change
below is the units correction, not Monte Carlo noise. Unemployment, Bank Rate,
the energy contribution (to two decimals) and the MP-shock scaling are unchanged.

## vs the BoE November 2026 MPR central projection (19 November 2026)

**The SVAR figures in this section are superseded.** The current ones are in
"Current run (25 December 2026, lag decay of the prior corrected)" at the top,
with the Q4 medians. The largest change is Bank Rate: 3.84 / 3.64 / 3.36 / 3.15 at
the end of 2026 / 2027 / 2028 / 2029, not the 3.9 to 4.0 below.

**Note, 24 December 2026.** The SVAR columns below use the importance weights
from before the correction and are kept as written. With the corrected
weights, the Q4 medians for 2026 / 2027 / 2028 / 2029 are CPI 3.50 / 3.30 /
3.18 / 3.10, GDP 1.86 / 1.04 / 1.33 / 1.40 and unemployment 4.84 / 4.87 /
4.91 / 4.91. The pre-Covid sample gives CPI 2.86 / 2.09 / 2.09 / 2.02 and GDP
1.82 / 0.95 / 1.11 / 1.42. Every BoE central figure for CPI, GDP and
unemployment is still inside the 68% band of the full sample.

BoE: November 2026 MPR (published 5 Nov 2026), Table 3.B, central projection,
conditioned on the market (OIS) Bank Rate curve; transcribed in
`data/external/boe_mpr_2026_11_table_3b.csv` and checked against a rendering of
the page. The November MPR publishes Q4 quarters, so the SVAR is read at Q4:
`scripts/run_external_comparison.py --quarters
2026Q3,2026Q4,2027Q3,2027Q4,2028Q3,2028Q4,2029Q3,2029Q4` at the defaults
(seed 20260812, 6,000 draws, data to 2026Q2, coefficients to 2025Q1, world CPI
seasonally adjusted). It reproduces the current run's Q3 rows exactly (413
accepted, ESS 194.5; CPI 2.95 / 3.50 / 3.09 / 3.10), so the Q4 rows are the
same run. Simple four-quarter rates on both sides (CPI D7BT, GDP ABMI,
unemployment MGSX).

**Information sets differ.** The SVAR's data end in 2026Q2; the MPR had the
September CPI print (3.5%) and conditions on the market curve for Bank Rate.
The near-term CPI gap is mostly that.

| Quarter | CPI SVAR (68%) | CPI BoE | GDP SVAR (68%) | GDP BoE | Unemp. SVAR (68%) | Unemp. BoE | Bank Rate SVAR | Bank Rate BoE curve | Energy pp SVAR | Energy pp BoE |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026Q4 | 3.52 (2.78-4.25) | 3.8 | 1.87 (1.05-2.67) | 2.2 | 4.84 (4.55-5.10) | 4.8 | 3.90 | 3.9 | 0.63 | 1.1 |
| 2027Q4 | 3.33 (1.99-4.76) | 4.0 | 1.01 (-0.18-2.30) | 1.0 | 4.87 (4.27-5.42) | 5.0 | 3.93 | 4.9 | 0.07 | 0.3 |
| 2028Q4 | 3.17 (1.74-4.58) | 2.0 | 1.32 (0.06-2.55) | 1.4 | 4.92 (4.09-5.69) | 5.1 | 3.97 | 4.9 | 0.04 | -0.5 |
| 2029Q4 | 3.13 (1.49-4.68) | 1.8 | 1.38 (0.02-2.71) | 1.6 | 4.92 (3.93-5.92) | 5.0 | 3.94 | 4.7 | 0.03 | 0.0 |

- **Every BoE central figure for CPI, GDP and unemployment is inside the SVAR's 68% band.** At these
  horizons the bands are wide enough that this says little about either forecast.
- **CPI:** the BoE is higher in 2026-27 (by 0.3 and 0.7pp; it has the September print and a 1.1pp
  direct energy contribution in 2026Q4 against the SVAR's 0.63) and lower from 2028 (by 1.2 and
  1.3pp), back near target. The SVAR has no target anchor and a unit root (largest companion
  eigenvalue 1.004), so it carries recent inflation forward, as in the July comparison.
- **Bank Rate:** the market curve the MPR conditions on rises to 4.9% by 2027Q4; the SVAR's median
  path stays near 3.9-4.0%, about 1pp lower from 2027. Scaling the identified monetary-policy shock
  as in the current run (-0.05 to -0.07pp of CPI per 35bp, partial equilibrium) puts the effect of
  a 1pp shortfall at roughly -0.14 to -0.20pp of CPI at h8-h13: a small part of the 1.2-1.3pp gap
  in 2028-29.
- **GDP:** within 0.35pp at every quarter; the BoE is higher in 2026Q4 (2.2 against 1.87).
- **Unemployment:** the satellite's median is flat near 4.9%; the BoE rises to 5.1% in 2028Q4. Only
  2026Q4 is inside the satellite's validated four-quarter horizon.
- Pre-Covid sample, same run, Q4 CPI medians 2.86 / 2.10 / 2.08 / 2.02, GDP 1.81 / 0.94 / 1.06 / 1.36.
- The 2026Q3 outturns against the stored forecasts are in `results/score_2026q3.md`.

## 2026Q2 data refresh (6 November 2026): the SVAR side, old -> new

The data now end in 2026Q2 (ONS quarterly national accounts of 30 Sep 2026,
CPI of 21 Oct, LMS of 20 Oct; vintage table in `data/README.md`). The forecast
origin moves from T = 2026Q1 to T = 2026Q2. The coefficient sample is still
1992Q1-2025Q1, but ONS Blue Book 2026 revised UK GDP history, so the
coefficients move a little too. `scripts/run_external_comparison.py`, same
defaults and seed (GitHub Actions run 42154335977): production 6000 draws, 473
accepted, ESS 209.0 (was 449, ESS 210.9); pre-Covid 260 accepted, ESS 118.9
(was 296, ESS 167). Parts 1-3 below are the 22 September analysis on the
2026Q1 data and have not been rewritten; where their SVAR numbers differ from
this table, this table is current. The BoE and OBR columns are unchanged
(July 2026 MPR, March 2026 EFO); the vintage-aligned BoE comparator is now
the November 2026 MPR, not used here.

2026Q3 is now a one-quarter-ahead forecast (it was two quarters ahead), so its
bands are narrower by construction.

CPI inflation, four-quarter %, production sample:
| Quarter | Median | 68% band |
|---|---|---|
| 2026Q3 | 2.64 -> 3.00 | 1.90-3.37 -> 2.51-3.43 |
| 2027Q3 | 3.00 -> 3.44 | 1.68-4.32 -> 2.02-4.77 |
| 2028Q3 | 2.98 -> 3.14 | 1.67-4.51 -> 1.76-4.61 |
| 2029Q3 | 3.02 -> 3.17 | 1.60-4.49 -> 1.67-4.62 |

GDP growth, four-quarter %, production sample:
| Quarter | Median | 68% band |
|---|---|---|
| 2026Q3 | 1.37 -> 1.59 | 0.59-2.21 -> 1.04-2.17 |
| 2027Q3 | 1.47 -> 1.20 | 0.19-2.68 -> -0.06-2.40 |
| 2028Q3 | 1.46 -> 1.23 | 0.06-2.75 -> 0.02-2.50 |
| 2029Q3 | 1.53 -> 1.35 | 0.10-2.80 -> 0.03-2.65 |

Other rows, production sample (median):
| Quarter | Unemployment % | Energy contribution pp | Bank Rate % |
|---|---|---|---|
| 2026Q3 | 4.96 -> 4.87 | 0.24 -> 0.68 | 3.76 -> 3.85 |
| 2027Q3 | 4.92 -> 4.84 | 0.08 -> 0.12 | 3.81 -> 3.92 |
| 2028Q3 | 4.88 -> 4.88 | 0.06 -> 0.05 | 3.87 -> 3.90 |
| 2029Q3 | 4.84 -> 4.89 | 0.06 -> 0.08 | 3.91 -> 3.91 |

Unemployment 68% bands: 4.84-4.90, 4.57-5.11, 4.31-5.45, 4.01-5.78 (last
actual 4.9% at 2026Q2, was 5.0% at 2026Q1). These carried GDP-path
uncertainty only; see the next paragraph.

**Unemployment bands with the satellite's own uncertainty (16 Nov 2026).**
The bands above mapped the GDP quantile paths through the fitted
GDP-unemployment equation, so they left out the equation's residual
(sigma 0.17pp per quarter) and its estimation uncertainty. Over 73 rolling
origins, 67 of them with a non-Covid target at each of h1-h4, those bands
covered 22-48% of outturns at 68% and 30-61% at 90%
(`results/unemployment_satellite_validation.json`, `band_coverage`). The
satellite now simulates along every GDP path with residual and coefficient
draws (`unemployment_predictive_bands`). Those bands covered 60-66% at 68%
(below nominal at every horizon, by one to one and a half binomial standard
errors) and 87%, 78%, 75% and 70% at 90% for h1-h4. So the 90% band is close
to nominal only one quarter ahead and still too narrow from two quarters
on.
*Updated 29 December 2026:* the backtest now uses the published model's GDP paths.
The old bands cover 15-36% and 24-61%, and the current ones 58-64% at 68% and 87%,
79%, 75% and 72% at 90%.

The table below is a fresh production run on 16 Nov, after the #30 Cholesky
factor (473 accepted, ESS 209.0). Both band columns come from the same GDP
paths. Its medians differ from the 6 Nov table above (4.88 and 4.89 at
2028Q3 and 2029Q3) by Monte Carlo path noise only. Medians are the
deterministic mapping of the GDP median, as before.

| Quarter | Median | 68%, GDP only (before) | 68%, joint (now) | 90%, GDP only (before) | 90%, joint (now) |
|---|---|---|---|---|---|
| 2026Q3 | 4.87 | 4.85-4.90 | 4.71-5.05 | 4.83-4.91 | 4.59-5.16 |
| 2027Q3 | 4.84 | 4.57-5.10 | 4.33-5.37 | 4.39-5.28 | 4.00-5.61 |
| 2028Q3 | 4.89 | 4.32-5.44 | 4.18-5.68 | 3.93-5.81 | 3.68-6.15 |
| 2029Q3 | 4.92 | 4.03-5.78 | 3.99-5.91 | 3.43-6.36 | 3.44-6.49 |

Only 2026Q3 (one quarter ahead) is inside the validated four-quarter
horizon. Rows from 2027Q3 on (h5 and beyond) are shown for comparison with
the BoE and the OBR; the satellite's point forecast is worse than no-change
beyond four quarters excluding Covid targets, and from two quarters on all
targets.

Pre-Covid sample (1992Q1-2019Q4) CPI medians: 2.22/1.99/2.02/2.01 ->
2.64/2.13/1.93/1.91; GDP medians 1.57/0.97/1.16/1.45 (not recorded before).

MP-shock scaling: Bank Rate on impact 0.106 -> 0.073pp; scaled to a 35bp
shortfall the CPI response is -0.10 to -0.04pp on YoY CPI (the 22 Sep run
gave -0.08 to -0.06pp; both are the CPI effect of 35bp more tightening). Max companion eigenvalue 1.004 [1.002, 1.009] (unchanged). Realised
annualised CPI: 1992Q1-2025Q1 2.42%, 1992Q1-2019Q4 2.04% (unchanged),
2021Q1-2023Q4 6.97% -> 6.96%, edge window 2023Q4-2026Q1 2.93% -> 2023Q4-2026Q2
2.96%.

What moved it: 2026Q2 is the energy-price quarter. In the new data real oil
is up 21.6 log points on the quarter, CPI energy 6.2, world CPI 1.9 and UK
CPI 0.8. The SVAR now has that quarter in its conditioning data, which the
22 September text below expected ("the row most likely to change"): the energy
contribution in 2026Q3 rises from 0.24 to 0.68pp, against 0.6 in the BoE
central projection, and near-term CPI rises from 2.64 to 3.00 (BoE 2.9). The
identified shocks at T are a world energy shock with weight 0.98 on the
inflationary sign (`results/forecast_summary.md`). The medium-term CPI plateau
rises from about 3.0% to about 3.15%, above the realised 2.96% edge drift, so
the Part 2.3(c) reading (the plateau tracks the edge drift) now holds less
tightly, with the energy shock still feeding through. GDP is 0.2-0.3pp weaker
from 2027.

## Part 1: vs the BoE July 2026 MPR central projection

Our forecast: unconditional SVAR, estimated 1992Q1-2025Q1, forecast origin T = 2026Q1
(last data quarter), 6000 draws / 449 accepted (7.5%), ESS 211, 5 stochastic paths per draw.
BoE: July 2026 MPR Table 3.B central projection, conditioned on the market Bank Rate curve
(3.8% 2026Q3, 4.2% thereafter). Same ONS series on both sides: CPI D7BT, GDP ABMI, four-quarter rates.

### CPI inflation, four-quarter, %
| Quarter | SVAR median | SVAR 68% | BoE central | Gap (SVAR-BoE) |
|---|---|---|---|---|
| 2026Q3 | 2.64 | 1.90-3.37 | 2.9 | -0.26 |
| 2027Q3 | 3.00 | 1.68-4.32 | 2.6 | +0.40 |
| 2028Q3 | 2.98 | 1.67-4.51 | 1.8 | +1.18 |
| 2029Q3 | 3.02 | 1.60-4.49 | 1.9 | +1.12 |

### GDP growth, four-quarter, %
| Quarter | SVAR median | SVAR 68% | BoE central | Gap |
|---|---|---|---|---|
| 2026Q3 | 1.37 | 0.59-2.21 | 1.1 | +0.27 |
| 2027Q3 | 1.47 | 0.19-2.68 | 1.1 | +0.37 |
| 2028Q3 | 1.46 | 0.06-2.75 | 1.7 | -0.24 |
| 2029Q3 | 1.53 | 0.10-2.80 | 1.6 | -0.07 |

BoE scenarios for context (CPI): milder 2.7/2.4/1.7/1.7; adverse 3.1/4.1/2.8/2.4.

### Read
- GDP: agreement throughout. Every BoE point sits inside the SVAR 68% band, gaps <= 0.4pp.
  The SVAR misses BoE's 2028 pickup (BoE has growth accelerating as the real-income drag fades;
  the SVAR flattens at ~1.46%).
- CPI near term: 2.64 vs 2.9 in 2026Q3. BoE has more data and forecasts higher: the July MPR puts
  a +0.6pp direct energy contribution into 2026Q3 CPI and a real-income drag through 2027. Our
  origin is 2026Q1 data, so the SVAR largely predates that shock - which also explains why BoE
  GDP runs 0.3pp BELOW ours in 2026-27.
- CPI medium term: the real divergence. BoE returns near target (1.8-1.9% by 2028-29); the SVAR
  sits flat at ~3.0%, ~1.15pp above, landing on BoE's adverse scenario (2.8% in 2028Q3).
- Mechanism, checked: the SVAR's median Bank Rate path barely moves - 3.74% in 2026Q2 rising to
  3.91% by 2029Q3, i.e. roughly the current 3.75% held flat - against BoE's conditioning curve of
  3.8% then 4.2% from 2027. So the SVAR delivers ~30-40bp LESS tightening than the market curve
  BoE conditions on, and has no target-anchoring mechanism at all. On where the ~3.0% plateau
  comes from, see 2.3(c) - it is not a sample average and not a steady state.
- Bands: the 68% CPI band is ~2.6pp wide by 2027 and spans BoE's central, milder and adverse
  paths - at this horizon the SVAR does not discriminate between them.

### Caveats
- (22 Sep) Run on system python 3.14 rather than the repo's `python313` conda env.
  449 accepted draws / ESS 211 against the forecast-revision run of the time
  (430 / 198) was Monte Carlo noise, not a specification difference; the two
  scripts differ in seed and draws.
- Vintage-aligned comparator would be the April 2026 MPR (data through ~2026Q1); July is used
  here as the latest published.

## Part 2: what causes the gap, and the OBR comparison

## 2.1 The OBR has no inflation equation to compare against

Source: the OBR's published 372-equation model, October 2025 vintage, as carried in the
PolicyEngine `obr-macroeconomic-model` repo at
`obr_macro/_data/obr_model_code_october_2025.txt`. Line numbers are that file's.

- Line 314: `'CPI = CPI(-1) * (CPIX^(1-W1) * CPIRENT^W1) / ...` - leading apostrophe;
  in EViews that is a COMMENT. The CPI equation is switched off.
- Line 284, under the annotation `'re-written to enable indirect T2 fix:`
  `dlog(MKR) = (dlog(CPI) - W1*dlog(CPIRENT) - (1-W1)*dlog(RPCOST)) / (1-W1)`
  i.e. the identity is inverted and solved for the retail mark-up MKR. CPI is the
  INPUT; the mark-up is the residual that absorbs whatever CPI is assumed to be.
- CPI then flows downstream only: into wages (line 232, `dlog(PSAVEI)` has a
  `+0.282*(dlog(CPI)-dlog(PMSGVA))` real-wage term) and into the consumption
  deflator (line 333, `PCE/PCE(-4) = CPI/CPI(-4)`). Nothing feeds back into CPI.
- The emulator's own scorecard agrees: `docs/calibration_scorecard.md` line 47 lists
  "CPI, CPI inflation, GDP deflator" as **passthrough (held at OBR value)**, 0.00% error
  by construction.

So there is no Phillips curve and no output-gap-to-inflation channel in the OBR model.
Its inflation forecast is a judgement path imposed exogenously. The comparison to make
is against that imposed path, not against an equation.

## 2.2 Three-way comparison at the same quarters

Data OBR calibrates on: March 2026 EFO detailed tables, `obr_efo_march_2026_economy.xlsx`,
Table 1.7 (CPI, year-on-year, ONS D7BT basis) and Table 1.1 (Real GDP, chain-linked
volumes, ONS ABMI basis) - the same two ONS series the SVAR and the BoE MPR use.

CPI inflation, four-quarter %:
| Quarter | SVAR median | SVAR 68% | BoE Jul-26 | OBR Mar-26 EFO |
|---|---|---|---|---|
| 2026Q3 | 2.64 | 1.90-3.37 | 2.9 | 2.08 |
| 2027Q3 | 3.00 | 1.68-4.32 | 2.6 | 2.01 |
| 2028Q3 | 2.98 | 1.67-4.51 | 1.8 | 2.02 |
| 2029Q3 | 3.02 | 1.60-4.49 | 1.9 | 2.00 |

GDP growth, four-quarter %:
| Quarter | SVAR median | SVAR 68% | BoE Jul-26 | OBR Mar-26 EFO |
|---|---|---|---|---|
| 2026Q3 | 1.37 | 0.59-2.21 | 1.1 | 1.22 |
| 2027Q3 | 1.47 | 0.19-2.68 | 1.1 | 1.61 |
| 2028Q3 | 1.46 | 0.06-2.75 | 1.7 | 1.59 |
| 2029Q3 | 1.53 | 0.10-2.80 | 1.6 | 1.53 |

The OBR CPI path in the workbook reads 2.021, 2.063, 2.081, 2.000, 2.000, 2.00015 for
2028Q3-2029Q4. It converges to the 2% target to three decimal places. That is not a
model result; it is the anchor written in by hand. BoE's central projection does the
same thing more softly (1.8-1.9%), via MPC judgement conditioned on the market curve.

## 2.3 What actually causes the SVAR's ~1pp CPI gap - decomposed

Two candidate mechanisms, both tested rather than asserted.

**(a) Rate path: small. ~0.06pp.**
The SVAR's own median Bank Rate goes 3.74% (2026Q2) -> 3.91% (2029Q3), i.e. broadly
today's 3.75% held flat, against BoE's conditioning curve of 3.8% then 4.2%. That is a
~35bp shortfall. The identified UK monetary policy shock moves Bank Rate 0.106pp on
impact and lowers YoY CPI by 0.018-0.024pp at h=8-13. Scaled to 35bp, the missing
tightening explains **0.06-0.08pp** of inflation at the 2028-29 horizon. This is a
partial-equilibrium scaling of the identified MP-shock IRF and ignores expectations /
anchoring effects the SVAR cannot represent - but on its own terms, essentially none
of the gap.

**(b) Estimation window: this is what sets the long-run level. ~1.0pp.**
Re-estimating on 1992Q1-2019Q4 (pre-Covid, so the 2021-23 inflation episode is out of
the parameters) and forecasting from the same 2026Q1 origin:

| Quarter | SVAR full (1992-2025Q1) | SVAR pre-Covid (1992-2019Q4) | BoE | OBR |
|---|---|---|---|---|
| 2026Q3 | 2.64 | 2.22 | 2.9 | 2.08 |
| 2027Q3 | 3.00 | 1.99 | 2.6 | 2.01 |
| 2028Q3 | 2.98 | 2.02 | 1.8 | 2.02 |
| 2029Q3 | 3.02 | 2.01 | 1.9 | 2.00 |

The pre-Covid SVAR lands on 2.0% - on top of the OBR and within 0.1-0.2pp of BoE, with
no anchor imposed and no conditioning path.

Read this carefully: it is NOT a controlled "spike in / spike out" test. The pre-Covid
VAR's median Bank Rate falls to **1.81%** by 2029Q3 - the 2010s low-rate regime, ~240bp
BELOW BoE's 4.2% conditioning curve. It delivers 2.0% inflation despite far looser policy
than either comparator. So the right reading is not "the spike raises inflation holding
policy fixed"; it is that **the VAR's entire long-run equilibrium - rates, inflation,
growth together - is whatever its estimation window says.** With 1992-2019 that
equilibrium is 2% inflation at ~1.8% Bank Rate; with 2021-23 added it is ~3% inflation at
~3.9% Bank Rate. Neither is anchored to anything; both are sample artefacts.

**(c) Why the plateau sits where it does: the VAR has a unit root, so it extrapolates
the local drift rather than reverting to anything.**

The maximum companion eigenvalue is above 1 on every accepted draw - 16th/50th/84th
percentiles 1.001 / 1.004 / 1.009 on the production sample, and 1.002 / 1.004 / 1.009
pre-Covid. `I - sum(A_l)` is therefore singular and **there is no finite unconditional
mean**: this model does not mean-revert, so the plateau is not a steady state and not a
sample average. It is the drift at the edge of the estimation data, projected forward.

That is exactly what the numbers show:

| Estimation sample | Realised annualised CPI inflation at the sample edge | Model plateau |
|---|---|---|
| 1992Q1-2025Q1 | 2.93% (2023Q4-2026Q1) | 2.98-3.02% |
| 1992Q1-2019Q4 | 2.04% (1992Q1-2019Q4) | 1.99-2.02% |

For contrast, realised annualised inflation was 6.97% across 2021Q1-2023Q4 and 4.27%
over 2019Q4-2026Q1, and the whole-sample average is 2.42%. The forecast tracks none of
those; it tracks the most recent drift.

So the model is not forecasting an inflation overshoot on any economic reasoning. It is
saying: UK inflation has run at about 2.9% since the spike ended, and nothing in this
specification pulls it back to 2%.

Note the replication imposes no stationarity restriction on the posterior draws (there is
none in `bvar.py` and none required by `SPEC.md`), which is standard for a Minnesota-prior
levels VAR but means mildly explosive draws are kept.

## 2.4 The one-line answer

The gap is not a monetary-policy-path disagreement and not a data-vintage artefact. It
is that BoE and OBR both impose a 2% anchor - OBR literally, as an exogenous CPI path
that converges to 2.000 because the model's CPI equation is commented out; BoE through
MPC judgement - while the SVAR has no anchor at all and, having a unit root, no mechanism
that could supply one. It extrapolates the drift at the edge of its data: 2.93% realised
since the spike ended gives a ~3.0% forecast; re-estimated pre-Covid, 2.04% realised gives
a 2.0% forecast. Put plainly, the SVAR is not forecasting an overshoot - it is forecasting
that recent inflation continues, and the disagreement with BoE and OBR *is* the 2% anchor.

GDP is a different story: all three agree (SVAR 1.4-1.5%, OBR 1.5-1.6%, BoE 1.1-1.7%),
because trend growth is far less sensitive to which sample you estimate on.

## Part 3: beyond CPI and GDP

Both comparators publish more than the two headline series, and this model (with
its unemployment satellite) produces more than two. Three further comparisons,
on the same four quarters.

Sources: BoE July 2026 MPR Table 3.B (central projection); OBR March 2026 EFO
Table 1.6 (ILO unemployment rate, 16+) and Table 1.9 (market-derived
assumptions). The energy CPI weight is OBR Table 1.19b: utilities 30 + fuels 30
per 1000, constant at 60/1000 across the forecast years.

### 3.1 Unemployment rate, %

Ours comes from the Okun satellite (`unemployment_satellite.py`), which maps the
GDP growth path into unemployment. In this 22 September run its bands carried
GDP-path uncertainty only -- no satellite residual uncertainty -- so they were
a lower bound (measured coverage and the corrected bands are in the 16 Nov
paragraph near the top). Fit: beta -0.047, R2 0.37, last actual 5.0% at 2026Q1.

| Quarter | Satellite median | 68% | BoE Jul-26 | OBR Mar-26 |
|---|---|---|---|---|
| 2026Q3 | 4.96 | 4.89-5.03 | 5.0 | 5.33 |
| 2027Q3 | 4.92 | 4.58-5.24 | 5.3 | 4.83 |
| 2028Q3 | 4.88 | 4.25-5.52 | 5.2 | 4.36 |
| 2029Q3 | 4.84 | 3.91-5.80 | 5.0 | 4.17 |

The three disagree on direction, which the headline GDP agreement hides. BoE has
unemployment RISING to 5.3% in 2027 and staying above 5%; the OBR has it FALLING
to 4.2%; the satellite has it drifting down gently to 4.8%. All three sit inside
the satellite's 68% band from 2027 onward, so this model does not discriminate
between a labour market that loosens and one that tightens. Note also that the
satellite inherits the flat ~1.45% GDP path, so its gentle decline is really a
statement about trend growth, not about the labour market.

### 3.2 Energy contribution to CPI inflation, pp

The model carries `cpi_energy` as one of its eight variables, so its energy-price
path times the CPI energy weight is directly comparable to the MPR's row (g).

| Quarter | Model | BoE Jul-26 | BoE milder | BoE adverse |
|---|---|---|---|---|
| 2026Q3 | 0.24 | 0.6 | 0.3 | 0.7 |
| 2027Q3 | 0.08 | -0.1 | -0.1 | 0.4 |
| 2028Q3 | 0.06 | -0.2 | -0.1 | -0.3 |
| 2029Q3 | 0.06 | 0.1 | 0.1 | -0.1 |

Near term the model is well below the Bank (0.24 against 0.6) and below even the
milder scenario. That is the 2026Q1 vintage showing: Brent was $78 in 2026Q1 and
$97 in 2026Q2, and the later quarter is not in these estimates. Further out the
model has energy contributing a small positive where the Bank has a small
negative -- the Bank's path embeds the energy price falling back, the model's
does not, for the same unit-root reason as Part 2.3(c).

This is the row most likely to change on the 2026Q2 refresh, and it feeds
straight back into the headline CPI comparison.

### 3.3 Bank Rate, %

| Quarter | Model median | BoE conditioning curve | OBR Mar-26 |
|---|---|---|---|
| 2026Q3 | 3.76 | 3.8 | 3.34 |
| 2027Q3 | 3.81 | 4.2 | 3.43 |
| 2028Q3 | 3.87 | 4.2 | 3.61 |
| 2029Q3 | 3.91 | 4.2 | 3.76 |

Not three forecasts of the same object: the BoE and OBR figures are market curves
they condition on (OBR Table 1.9 is explicitly "market-derived assumptions"), and
the two were struck four months apart on different curves. Only the model's is a
forecast. Read it as a spread rather than a disagreement -- but note ours sits
between the two, roughly 35bp below the curve the MPR conditions on and 30-45bp
above the curve the OBR assumed in March.

### 3.4 Worth doing, not done here

- **Oil and sterling.** The OBR's March assumptions were $62.9-65.2 a barrel
  across 2026-29 (Table 1.9). Brent printed $97 in 2026Q2. That is a large miss on
  a conditioning assumption, and it propagates into the whole EFO inflation path.
  Our own `oil_price` variable is real and sterling-denominated (GBP deflated by
  CPI, see `scripts/download_data.py`), so it is not directly comparable to a
  dollar price without a conversion, which is why it is left out here.
- **Forecast accuracy, not forecast levels.** The comparison that would actually
  settle anything is this model's `results/rolling_evaluation.json` against the
  Bank's own Forecast Evaluation Report (January 2026): scored errors at matched
  horizons, rather than one path against another. That is a separate exercise.
