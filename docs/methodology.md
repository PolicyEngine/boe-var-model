# Methodology

Writeup of the method in Brignone & Piffer (2025), *A structural VAR model
for the UK economy*, Bank of England Macro Technical Paper No. 3, and of how
this Python replication implements it. Section/equation numbers refer to the
paper (`docs/a-structural-var-model-for-the-uk-economy.pdf`).

## 1. Model

The reduced-form model is a VAR(p) in levels with a constant and Covid-19
dummies (paper eq. 1):

```
y_t = Σ_{l=1..p} Π_l y_{t-l} + c + Σ_{c=1..q} δ_c d_{t-c} + u_t,
u_t ~ N(0, Σ)
```

- `y_t` is k×1 with k = 8 variables (Section 2 below).
- `Π_l` are k×k autoregressive coefficient matrices, `c` a k×1 constant.
- The dummies `d` cover the six quarters 2020Q1–2021Q2 (one dummy per
  quarter, value 1 in that quarter, 0 otherwise), absorbing the extreme
  Covid observations.

Reduced-form innovations map to structural shocks (eqs. 2–3):

```
u_t = B ε_t,      ε_t ~ N(0, I_k),      Σ = B B'.
```

`B` is parameterised through the Cholesky factor of Σ and an orthogonal
matrix Q (eq. 4):

```
B = chol(Σ) · Q,      Q'Q = I.
```

Any orthogonal Q yields the same reduced-form fit; identification consists
of restricting the set of admissible Q.

## 2. Variables and transformations (Table 1)

Quarterly data; estimation sample **1992Q1–2025Q1** (originally **1992Q1–2023Q2**) (start of UK inflation
targeting; last year of data reserved because recent data are revision-
prone). Data through 2026Q2 are kept for the paper's forecast-revision
exercises. With data to 2026Q2 the paper's rule gives 2025Q2; the sample
end was set on the 2026Q1 vintage and stays at 2025Q1 until the next data
refresh, when it moves with the data (`docs/decisions.md`, decision 2). Ordering is fixed — the zero restrictions below reference it.

| # | Variable | Enters model | Shown in figures |
|---|----------|--------------|------------------|
| 1 | Real World GDP (UK-trade-weighted) | 100·log | YoY growth |
| 2 | World CPI (UK-trade-weighted)      | 100·log | YoY growth |
| 3 | Real oil price in sterling         | 100·log | YoY growth |
| 4 | Bank Rate                          | level (%) | level |
| 5 | Sterling exchange-rate index (ERI) | 100·log | level |
| 6 | UK CPISA (seasonally adjusted CPI) | 100·log | YoY growth |
| 7 | UK CPI Energy                      | 100·log | YoY growth |
| 8 | Real UK GDP                        | 100·log | YoY growth |

CPI Energy is included to capture the combined role of oil *and gas* prices
in UK CPI, which helps identify the world energy shock. A fall in the ERI
is a sterling depreciation.

## 3. Identification (Table 2)

Six of the eight shocks are identified: world demand (WD), world energy
(WE), world supply (WS), UK demand (UD), UK supply (US), UK monetary policy
(MP). Two are left unidentified — one global (U1), one UK-specific (U2) —
to absorb residual volatility. Restrictions apply **on impact only**
(no restrictions at longer horizons, and none on B⁻¹).

Reproduction of Table 2 (rows = variables, columns = shocks; blank =
unrestricted):

| Variable    | WD | WE | WS | U1 | UD | US | MP | U2 |
|-------------|----|----|----|----|----|----|----|----|
| World GDP   | +  | +  | +  |    | 0  | 0  | 0  | 0  |
| World CPI   | +  | −  | −  |    | 0  | 0  | 0  | 0  |
| Oil price   |    | −  |    |    | 0  | 0  | 0  | 0  |
| Bank Rate   |    |    |    |    | +  |    | +  |    |
| Exch. rate  |    |    |    |    |    |    |    |    |
| UK CPISA    | +  | −  | −  |    | +  | −  | −  |    |
| CPI Energy  | +  | −  | 0  |    |    |    |    |    |
| Real UK GDP | +  | +  | +  |    | +  | +  | −  |    |

Economic content:

- **Small-open-economy block:** UK shocks (UD, US, MP) and the UK
  unidentified shock (U2) have zero contemporaneous impact on the three
  world variables (rows 1–3). U1, the global unidentified shock, is *not*
  subject to this zero block — that is what makes it "global".
- **World demand (+):** raises world and UK GDP and world and UK CPI.
- **World energy (expansionary/disinflationary):** raises world and UK real
  GDP, lowers world CPI, oil prices, UK CPI and CPI energy.
- **World supply (+):** raises world/UK GDP, lowers world/UK CPI; the zero
  on CPI energy on impact exogenises it with respect to the world energy
  shock.
- **UK demand (+):** raises UK GDP, UK CPI and Bank Rate.
- **UK supply (+):** raises UK GDP, lowers UK CPI.
- **UK monetary policy (tightening):** raises Bank Rate, lowers UK CPI and
  UK GDP.

The paper notes (fn. 3) it does not additionally require that unidentified
shocks avoid repeating the sign patterns of identified ones (impossible for
the UK unidentified shock in this specification), and reports robustness to
dropping the oil price and using a single restricted global unidentified
shock.

## 4. Estimation

Bayesian, following **Giannone, Lenza & Primiceri (2015)**: a Minnesota
(normal-inverse-Wishart) prior on the autoregressive parameters, centred on
a random walk for each variable, combined with the **sum-of-coefficients**
prior (which, per Bergholt et al. 2024, reduces uncertainty around the
deterministic component). Covid-19 is handled with dummies for 2020Q1–2021Q2
in the spirit of the **pandemic prior** of Cascaldi-Garcia (2022). The
authors report robustness to ending the sample before Covid.

In this replication the posterior is the standard conjugate NIW: draw Σ
from an inverse Wishart and coefficients Π from a matrix normal conditional
on Σ (`src/boe_var/bvar.py`).

The prior standard deviation of the coefficient on variable j at lag l in
equation i is λ s_i / (l s_j), so it falls as one over the lag and the prior
variance as one over the lag squared (Giannone, Lenza and Primiceri, ECB
Working Paper 1494, p. 11). Until 25 December 2026 the code had l² in the
standard deviation, which shrank distant lags too hard (issue #57,
`docs/decisions.md`).

## 5. Drawing Q — Arias, Rubio-Ramírez & Waggoner (2018)

For each posterior draw (Π, Σ):

1. Compute `L = chol(Σ)`.
2. Draw Q so that the **zero restrictions hold exactly**: build Q column by
   column; for shock j, draw a standard normal vector, project it onto the
   null space of (a) the zero restrictions applying to column j expressed in
   terms of `L·q_j`, and (b) the previously drawn columns; normalise.
3. Compute `B = L·Q` and check the **sign restrictions** column by column.
   Flip a column's sign if that satisfies its restrictions (sign of a
   column of Q is not identified). Accept the draw only if all sign
   restrictions hold; otherwise reject (accept/reject à la Uhlig 2005).

The paper speeds this up by combining Arias et al. (2018) with **Chan,
Matthes & Yu (2025)**: because the uniform (Haar) distribution over
orthogonal matrices is invariant to column permutations and sign flips, all
orderings of the columns of B are searched for one satisfying the sign
restrictions before rejecting, materially reducing the cost of reaching
10,000 accepted draws. (With zero restrictions, permutations are only valid
among columns sharing the same zero pattern — here {WD, WE, U1} and
{UD, US, MP, U2}, with WS on its own; `identification.BLOCKS`.)

When several orderings satisfy the signs, one is kept at random. A rotation
with n valid orderings is then proposed 1/n times as often as it should be, so
its importance weight is multiplied by n, the product of the counts in the
three blocks (`identification.count_relabellings`). Column sign flips do not
count: a restricted shock allows one sign only, and the free sign of an
unidentified shock is the same factor for every draw. The weight was missing
before 24 December 2026 (`docs/decisions.md`).

The paper uses **10,000 accepted draws**. The committed figures here use 586
accepted out of 10,000 posterior draws (ESS 237, `results/summary.md`).
One rotation is tried per posterior draw, so the accepted count follows
from `--draws`; `--accepted` only sets a floor on the posterior draws.

**Recommended draws for the next forecast comparison in this repository
(`results/forecast_vs_boe_obr.md`): 100,000** (a recommendation, not yet used;
archived rounds stay as they are). This does not change the hosted tool or new
PolicyEngine/macro rounds, which use 10,000 draws by default for speed; by the
same scaling their medians carry about 0.06pp of simulation noise for CPI,
0.05pp for GDP and 0.08pp for Bank Rate. At the 6,000 draws used here so far,
one run's medians carry a simulation noise of up to 0.08pp
for CPI, 0.07pp for GDP and 0.10pp for Bank Rate (standard deviation over 64
seeds, horizons to 2029Q4). At 60,000 draws CPI and GDP are under 0.03pp at
every horizon, but Bank Rate is still 0.034pp. At 80,000 all three are, with
Bank Rate at 0.029pp, so 100,000 leaves a small margin. The 68% band edges
stay noisier: up to 0.040pp at 80,000, for Bank Rate. On a GitHub Actions
runner 80,000 draws take 48 seconds on average (83 at most) and 120,000 take
72 (123 at most), so 100,000 take about one minute for each estimation
sample, or about two minutes for the full-sample and pre-Covid runs. They give
about 7,000 accepted draws. The command is
`python scripts/run_external_comparison.py --draws 100000`. The noise figures
come from a one-off GitHub Actions run (51596601833) and are not stored in the
repository. **They were measured on the prior before issue #57.** On the
corrected prior fewer draws are accepted and the noise at 6,000 draws is higher:
up to 0.11pp for CPI, 0.09pp for GDP and 0.13pp for Bank Rate (256 seeds,
`results/data_vintage_comparison.md`). So 100,000 may leave no margin, and has
not been remeasured.

## 6. Outputs and what they mean

- **Impulse responses (Figs. 2–3):** dynamic response of each variable to a
  one-standard-deviation structural shock, computed from the companion form
  of (Π) and impact matrix B; reported as pointwise posterior median with
  68%/90% credible bands across accepted (posterior draw, Q) pairs.
- **Forecast-error variance decompositions (Fig. 4):** share of the
  h-step-ahead forecast-error variance of each variable attributable to
  each shock. `analysis.fevd` returns the **(h+1)**-step-ahead variance in
  column `h`, so the paper's "one year after the shocks" is column 3; use
  `analysis.fevd_horizon_index(4)` rather than writing the index by hand.
  The paper's Figure 4 reports posterior **means** of shares of *total*
  forecast-error variance and does not renormalise over the identified
  shocks, so the paper-comparable statistic is the `mean` column of
  `analysis.fevd_group_shares`. The renormalised sum-of-per-shock-medians
  table in `results/summary.md` is a different quantity — the per-shock
  medians do not add to 1, and rescaling them to 100% inflates the
  identified shares by roughly a third.
- **Estimated structural shocks (Fig. 5):** `ε_t = B⁻¹ u_t` evaluated at
  each accepted draw; the posterior median series shows when demand/supply/
  policy shocks hit.
- **Historical decompositions (Fig. 6):** additive decomposition of each
  variable's deviation from its deterministic path into cumulative
  contributions of each structural shock (plus initial conditions),
  answering "which shocks explain the data at each date".

## 7. Differences from the paper

Explicit deviations of this replication:

1. **Proxy world series.** The Bank's internal UK-trade-weighted world GDP
   and world CPI are unpublished; we use weighted OECD/IMF aggregates
   (and FRED-sourced components). Global-block results are therefore only
   qualitatively comparable.
2. **Real oil price construction.** Brent USD converted to sterling and
   deflated by UK CPI; the paper does not fully specify its construction.
3. **Lag length assumed p = 4.** The paper does not state p; 4 is standard
   for quarterly data and is a parameter in this code.
4. **Pandemic prior.** The six Covid dummies enter as exogenous regressors
   with a loose prior (precision `eps_const` = 0.001). That is the
   Cascaldi-Garcia (2022) pandemic prior with φ = 0.001. His paper asks only
   for a very small φ to make the prior uninformative. His published code
   names 0.001 as that value, but its default is to choose φ by marginal
   likelihood, which we do not do. A separate φ for the dummy columns is not
   exposed.
5. **Prior hyperparameters.** GLP (2015) treat prior tightness
   hierarchically; the paper does not report the chosen values. The
   committed run uses λ = 0.2, μ = 1 (sum-of-coefficients) and θ = 1
   (dummy-initial-observation prior), set in `run_replication.py`;
   `--optimize-hyper` selects them by marginal likelihood instead, but is
   not used for the committed figures. The forecast, coverage, rolling and
   external-comparison scripts use the `BVAR` defaults, which leave the
   dummy-initial-observation prior off (θ = None); forecast medians differed
   by 0.02pp or less between the two when last checked, before issue #57.
   Brignone and Piffer (p. 10) name only the Minnesota and
   sum-of-coefficients priors. The dummy-initial-observation prior in the
   structural run is our addition, from GLP.
   Three more differences:
   - *Scales.* Each variable's scale is the residual standard deviation of an
     AR(1) on the whole sample, Covid quarters included. GLP estimate the
     scales. Cascaldi-Garcia uses an AR(p) with the VAR's own p, on the whole
     sample. An alternative without the Covid quarters was measured and not
     adopted (PR #55).
   - *Degrees of freedom.* The inverse-Wishart prior here is equivalent to
     d = n. GLP use d = n + 2 (p. 11). The posterior degrees of freedom are 146
     in the structural run, against 148 on their rule. That makes the
     posterior-mean residual standard deviations about 0.7% larger. It does not
     move the best λ. A correction is proposed for the next regeneration (issue
     59).
   - *Comparing marginal likelihoods.* With dummy columns in the model the
     level of the marginal likelihood depends on the loose prior on them
     (`eps_const`): it moves by 110.5 for each factor of ten. So the values in
     `explosive_draws.log_marginal_likelihood` of
     `results/covid_volatility_evaluation.json` cannot be compared across the
     three Covid treatments: −1717.8 with dummies, −1675.2 without and −1481.9
     with volatility scaling. Comparisons within one specification, such as
     those over λ and μ, are safe.
6. **Fewer accepted draws.** 586 accepted identification draws (ESS 237)
   versus the paper's 10,000; credible bands are correspondingly noisier.
7. **Column-permutation search** is implemented only within groups of
   shocks sharing identical zero-restriction patterns (see Section 5), the
   only relabelling that preserves the zero restrictions.
8. **Data vintages.** The paper uses the vintages available for the August
   2024 Monetary Policy Report; we use current vintages, so revised data
   will differ, particularly for recent quarters.
9. The forecast-revision exercise of Section 5 of the paper (structural
   narrative for round-to-round forecast revisions) is implemented in
   `scripts/run_forecast_revision.py` (Figures 1 and 7–9,
   `results/forecast_summary.md`). It is compared with the paper
   qualitatively only, as are Figures 4–6.
10. **Impulse-response magnitudes (Figures 2–3)** are compared numerically
   in `results/irf_vs_paper.md`. The paper's medians are read from the
   vector drawing in the PDF, because the paper publishes no table
   (`data/external/README.md` gives the method, its checks and its limits).
   Impact responses agree to within about a tenth at the median. At longer
   horizons this replication's Bank Rate responses are more persistent and
   its price responses smaller than the paper's. The gap narrowed when the lag
   decay was corrected (issue #57): UK CPI five years after a policy
   shock is 0.31% lower here and 0.42% lower in the paper.
