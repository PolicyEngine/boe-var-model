# boe-var-model

Python replication of **Bank of England Macro Technical Paper No. 3** —
*"A structural VAR model for the UK economy"*, Davide Brignone and Michele
Piffer (July 2025).

The paper documents the Bayesian structural VAR the Bank uses to disentangle
domestic and global drivers of the UK business cycle: eight quarterly
variables (three global, five UK), identified with zero and sign restrictions
into six structural shocks (world demand, world energy, world supply, UK
demand, UK supply, UK monetary policy) plus two unidentified residual shocks.
This repo re-implements the pipeline in Python: data assembly, Bayesian
estimation with a Minnesota/NIW prior, Arias–Rubio-Ramírez–Waggoner (2018)
identification, and the standard outputs (IRFs, FEVDs, estimated shocks,
historical decompositions), compared qualitatively to Figures 2–6 of the
paper.

See `SPEC.md` for the full replication spec and `docs/methodology.md` for a
writeup of the method and of where this replication deviates from the paper.

## Repository layout

```
├── SPEC.md                 # original replication spec (July 2026; see docs/methodology.md for current)
├── docs/
│   ├── a-structural-var-model-for-the-uk-economy.pdf   # the paper
│   ├── methodology.md      # method writeup + differences from the paper
│   ├── band_decision.md    # why the 90% bands under-cover (#12)
│   ├── decisions.md        # dated modelling decisions and the evidence for each
│   └── improvements.md     # fidelity gaps from the toolbox review, with status
├── src/boe_var/            # package (src layout)
│   ├── data.py             # load_data() -> transformed quarterly DataFrame
│   ├── bvar.py             # BVAR class: NIW posterior sampling, marginal likelihood
│   ├── identification.py   # zero/sign restrictions, draw_Q, identify, importance weights
│   ├── analysis.py         # IRFs, FEVDs, shocks, historical decompositions
│   ├── forecast.py         # forecasts, fan bands, forecast revisions
│   ├── evaluation.py       # rolling-origin point evaluation, code-version hash
│   ├── covid_volatility.py # opt-in Lenza-Primiceri Covid volatility scaling
│   ├── common_sv.py        # opt-in common stochastic volatility (CCM 2016); not the default
│   ├── variable_sv.py      # opt-in variable-specific stochastic volatility; not the default
│   ├── unemployment_satellite.py  # GDP growth -> unemployment mapping
│   ├── _data/, _results/   # packaged copies of data/ and results/*.md
├── scripts/
│   ├── download_data.py    # fetch raw series -> data/boe_var_data.csv
│   ├── run_replication.py  # estimate, identify, write fig2-fig6 + summary.md
│   ├── run_forecast_revision.py   # paper section 5: fig1, fig7-fig9, forecast_summary.md
│   ├── run_rolling_evaluation.py  # results/rolling_evaluation.json
│   ├── run_coverage_evaluation.py # results/coverage_evaluation.json
│   ├── run_covid_volatility_evaluation.py # results/covid_volatility_evaluation.json
│   ├── run_common_sv_evaluation.py, run_variable_sv_evaluation.py # opt-in SV, held out (outputs not committed; see docs/band_decision.md)
│   ├── run_satellite_validation.py # results/unemployment_satellite_validation.json
│   ├── run_lambda_sensitivity.py # results/lambda_sensitivity.{json,md}: accuracy and coverage at other prior tightness (report only)
│   ├── run_prior_sensitivity.py # results/prior_sensitivity.{json,md}: impulse responses and variance shares over a 3 × 4 prior grid (report only)
│   ├── report_prior_sensitivity.py # tags those results, allowing for simulation noise
│   ├── run_coverage_by_origin.py # results/coverage_by_origin.json: band scores per forecast origin
│   ├── build_evaluation.py # results/evaluation.json: benchmark rows read by PolicyEngine/macro (--check in CI)
│   ├── run_external_comparison.py # numbers in results/forecast_vs_boe_obr.md
│   ├── extract_paper_irf_medians.py # paper Figs 2-3 medians from the PDF's vector drawing (needs PyMuPDF)
│   ├── run_irf_reference.py # results/irf_reference.json, results/irf_vs_paper.md (issue #11)
│   ├── score_2026q3.py     # stored 2026Q3 forecasts vs first outturns -> results/score_2026q3.md
│   ├── run_global_share_seeds.py # results/global_share_seeds.{json,md}: how often the variance-share tests pass, seed by seed
│   ├── compare_data_vintages.py # two datasets, many seeds -> results/data_vintage_comparison.md
│   ├── compare_ecb_seasonal.py # world CPI adjustment vs the ECB's -> results/ecb_seasonal_check.md
│   ├── check_coverage_determinism.py # rerun coverage, compare with the committed file (CI, manual)
│   └── band_decision_tables.py    # tables in docs/band_decision.md
├── data/                   # assembled data + data/README.md (vintages); raw data git-ignored
│   └── external/           # append-only comparators and outturns (MPR, ONS, BoE, ECB), with provenance
├── results/                # figures, summaries and evaluation JSON
├── tests/                  # fast suite; slow/calibration markers (see pyproject.toml)
├── .github/workflows/      # ci.yml (lint, tests, nightly slow job, manual determinism and reproduction jobs);
│                           # notify-macromod.yml (tells PolicyEngine/macro on push to main)
├── RESOURCES.md            # annotated links: paper, code, methods, data
└── pyproject.toml          # package boe_var
```

## Quickstart

Python 3.11 or later. With [uv](https://docs.astral.sh/uv/) (what CI uses):

```bash
uv sync
uv run python scripts/download_data.py     # builds data/boe_var_data.csv
uv run python scripts/run_replication.py   # writes figures + summary to results/
uv run pytest -q -m "not calibration and not slow"
```

`pip install -e .` in any Python 3.11+ environment also works.

Outputs land in `results/`: `fig2_irf_world.png`, `fig3_irf_uk.png`,
`fig4_fevd.png`, `fig5_shocks.png`, `fig6_hist_decomp.png`, `summary.md`.

## Toolboxes that can replicate the paper's method (zero + sign restrictions, Minnesota prior)

| Resource | Exact URL |
|---|---|
| BEAR toolbox (ECB, MATLAB — Bayesian VAR with sign/zero restrictions, used widely in central banks) | https://github.com/european-central-bank/BEAR-toolbox |
| BEAR on MATLAB File Exchange | https://www.mathworks.com/matlabcentral/fileexchange/103370-bear |
| Cesa-Bianchi VAR Toolbox (MATLAB — IRFs, FEVD, historical decompositions, sign restrictions; he's a BoE economist cited in the paper) | https://github.com/ambropo/VAR-Toolbox |
| bsvarSIGNs (R — directly implements Arias–Rubio-Ramírez–Waggoner 2018, the exact algorithm this paper uses) | https://github.com/bsvars/bsvarSIGNs (docs: https://bsvars.org/bsvarSIGNs/) |
| Arias et al. (2018) original replication files | Econometrica page (zip in "Supplemental Material"): https://www.econometricsociety.org/publications/econometrica/2018/03/01/inference-based-structural-vector-autoregressions-identified ; Jonas Arias' site: https://sites.google.com/site/jonasarias/home |
| Haroon Mumtaz — Bayesian econometrics for central bankers, incl. sign-restriction VAR MATLAB code | https://sites.google.com/site/hmumtaz77/code |
| Michele Piffer's own code page (paper co-author) | https://michelepiffer.github.io/#codes |

## The paper itself (no official replication package released)

- BoE page: https://www.bankofengland.co.uk/macro-technical-paper/2025/a-structural-var-model-for-the-uk-economy
- BoE paper PDF: https://www.bankofengland.co.uk/-/media/boe/files/macro-technical-paper/2025/a-structural-var-model-for-the-uk-economy.pdf
- Companion paper PDF: https://michelepiffer.github.io/pdf_research/BrignonePiffer_StucturalForecastAnalysis.pdf

See `RESOURCES.md` for the full annotated list (method papers, data sources).

## Caveats

- **World aggregates are proxies.** The paper uses the Bank's internal
  UK-trade-weighted world GDP and world CPI series, which are not published.
  We proxy them with weighted aggregates from OECD/IMF sources, so global
  blocks will not match the paper exactly.
- US CPI for October 2025 was never published and is interpolated
  (`data/README.md`).
- **No official replication package exists.** The Bank has not released code
  or data for MTP No. 3; this replication is reconstructed from the paper's
  description and standard references, and can only be validated
  qualitatively against the published figures.
- The paper does not state the lag length; we assume p = 4 (a parameter).
- Fewer accepted identification draws: the committed figures use 652
  accepted draws out of 10,000 posterior draws (importance-weight ESS 268,
  `results/summary.md`, `--draws 10000`), against the paper's 10,000
  accepted. One rotation is tried per posterior draw, so `--accepted` only
  sets a floor on the number of posterior draws, not the number accepted.
  The Covid quarters enter as six exogenous dummies with a loose prior,
  which matches the Cascaldi-Garcia pandemic prior at its uninformative
  default (`docs/improvements.md` item 6). See
  `docs/methodology.md` for the full list of differences.

## Known failures

Read these before quoting a forecast, a band or an impulse response.

- **No forecast skill over a drifting random walk or an AR(1).** In the
  rolling-origin evaluation (50 origins, 2026Q2 data), no variable × horizon
  is significantly more accurate than a random walk with drift or an AR(1)
  once the 64 tests per benchmark are adjusted together (Benjamini–Hochberg
  q < 0.05 in 0 of 64, both specifications). Against a plain random walk
  (no drift), each specification has 1 of 64, world CPI one quarter ahead
  (relative RMSE 0.63, q = 0.049 in both). UK CPI
  (0.62–0.63) and, in the published specification, world GDP (0.96) are
  just above the line at q = 0.05–0.06 (`results/rolling_evaluation.json`,
  `multiplicity` and `production_spec`).
- **The 90% bands are too narrow.** Raw production-spec 90% bands for
  year-on-year UK GDP growth, the basis of the published fan, cover 88% of
  outturns one quarter ahead, falling to 74% at eight quarters
  (`results/coverage_evaluation.json`, `coverage_yoy`). The 68% band covers
  62% of year-on-year GDP outturns at eight quarters. UK CPI is worse: the
  raw 90% band for year-on-year UK CPI inflation covers 76% of outturns one
  quarter ahead and 56% at eight quarters, and the 68% band covers 56% and
  46% (same file, `production_spec.coverage_yoy`, `cpisa`). On the GDP level the
  same bands cover 70% and 52%. The two bases differ beyond four quarters
  (issue #27). A fan drawn in year-on-year growth should use
  `band_scale_factors_yoy`; the UK GDP 68% factor at eight quarters is 1.13
  on that basis and 1.41 on levels. Rescaling the bands to measured
  coverage, scored on held-out origins, lifts the 90% band from 77% to 83%
  across all variables and horizons on levels, and from 77% to 83% year on
  year (`calibration_holdout`, production spec, rolling origin). The choice
  between labelling and dropping the 90% band is issue #12. The evaluation
  uses 1,000 posterior draws per origin. The Cholesky shock factor gives
  the same cells on every machine tested (issue #26).
- **Unemployment bands: the satellite's own uncertainty is now included;
  the 90% band is still too narrow from two quarters on.** Until 16 Nov
  2026 the unemployment satellite mapped the GDP quantile paths through its
  fitted equation and left out the equation's residual (0.17pp per quarter)
  and estimation uncertainty. Over 73 rolling origins (67 with a non-Covid
  target at each horizon) those bands covered 22–48% of outturns at 68% and
  30–61% at 90% (h1–h4). `unemployment_predictive_bands` now simulates
  along every GDP path with residual and coefficient draws. Those bands
  covered 60–66% at 68%, below nominal at every horizon, and 87%, 76%, 75%
  and 70% at 90% for h1–h4
  (`results/unemployment_satellite_validation.json`, `band_coverage`).
  Only h1–h4 is validated. The point forecast's RMSE relative to no-change
  is 0.82–0.99 at h1–h4 excluding Covid targets and about 1.4 beyond, and
  on all targets it is worse than no-change from two quarters on (1.12,
  1.31, 1.35 at h2–h4).
- **Monetary-policy level effects do not fade.** The posterior has a unit
  root: 99.2% of 10,000 posterior draws of the published specification have
  a largest companion eigenvalue above 1 (median 1.004;
  `results/covid_volatility_evaluation.json`, `explosive_draws`), and
  nothing truncates explosive draws. For the same reason the medium-term
  CPI forecast carries recent inflation forward (about 3%) instead of
  returning to 2%: the model has no inflation anchor. The GDP and
  CPI level responses to a monetary-policy shock stay away from zero out to
  80 quarters (PR #17 and its verification comment).
- **Impulse responses are more persistent in the policy rate, and smaller
  in prices, than the paper's.** The paper gives its impulse responses only
  as figures; their medians were read from the vector drawing in the PDF
  (`data/external/README.md`) and set against the published run
  (`results/irf_vs_paper.md`, `results/irf_reference.json`, issue #11). On
  impact the two agree: for the 23 responses Table 2 restricts in sign,
  this replication's median is 0.88 to 1.49 times the paper's (median 1.21)
  for 22 of them. The paper's median is inside this replication's 90%
  credible set at 92% of 1,008 points and inside the 68% set at 77%, and
  the two medians share a sign at 83%. The differences are at longer
  horizons. After a one-standard-deviation monetary-policy shock, Bank
  Rate is 8bp higher on impact in the paper and 9bp here, but after five
  years it is 1bp higher in the paper and still 5bp here; UK CPI is 0.21% lower here and
  0.42% lower in the paper. Five of the seven panels where the paper's
  median leaves the 90% set involve a world series that is a proxy here
  (four world CPI, one world GDP).
  Re-running with the paper's own sample end (2023Q2) or with two lags
  does not close the gap (`docs/decisions.md`, 25 November 2026; those runs
  used the importance weights from before the 24 December correction).
  Loosening the Minnesota prior from λ = 0.2 to the marginal-likelihood
  optimum (λ = 1.04) does close much of it: Bank Rate is 2.0bp higher after
  five years and UK CPI 0.35% lower (`results/prior_sensitivity.md`). It does
  not forecast better on average, though (PR #39). The published run still
  uses λ = 0.2.
- **Some structural conclusions depend on the prior.** Over 12 priors (λ
  0.2 to 1.04, μ 0.3 to 5) the median UK GDP response 20 quarters after a
  world supply shock is lower in 5 and higher in 7, three of them within simulation
  noise of zero, so its sign should not be quoted. The falls in UK GDP and UK
  CPI after a monetary-policy tightening hold in all 12, clear of simulation
  noise. The global share of UK CPI variance is within 5 points of 50% in all
  12, clear of simulation noise by a small margin: 2.3 standard errors in the
  closest cell, where the previous data gave 1.8
  (`results/prior_sensitivity.md`).
- **Year-on-year rates are log differences.** `forecast.py` computes YoY as
  a difference of 100·log levels, about x²/200 below the simple rates the
  BoE and OBR publish (0.04pp at 2.8%). The external comparison
  (`results/forecast_vs_boe_obr.md`) converts to the simple basis with
  `forecast.yoy_pct` (PR #18). `forecast_summary.md`, `fig1`, `fig8` and
  `fig9` stay on the log basis, because the forecast-revision identity is
  linear in logs, and each says so: the summary carries a basis line and
  the figure axes read "log basis". Band coverage is the same on either
  basis (`tests/test_coverage_yoy.py`).
