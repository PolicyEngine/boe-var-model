# Replication summary

- Posterior draws: 10000; accepted identified draws: 575 (acceptance rate 5.8%); lags: 4; seed: 20260812.
- Importance-weight effective sample size (ESS): 226.1.
- Sample: 1992Q1–2025Q1 (133 quarters).
- Hyperparameters: lam = 0.2000, mu = 1.0000, theta = 1.0000.

## FEVD at the 1-year horizon (4-quarter-ahead forecast error)

Sum of the per-shock posterior medians, renormalised to 100%. This is the historical presentation and is kept for continuity, but the median of a sum is not the sum of medians -- see the posterior table below for the group share formed on each draw.

| Variable | Identified global | Identified domestic | Unidentified |
|---|---|---|---|
| UK GDP | 38.1% | 39.5% | 22.4% |
| UK CPI | 57.4% | 23.6% | 19.1% |

### Posterior of the group share (formed per draw)

The same 4-quarter-ahead shares, but summed over each group **on every accepted draw** before quantiles are taken. This is the quantity the ~40% / ~50% claim is about and it comes with a band; the point estimates differ from the table above because the median of a sum is not the sum of medians.

The **mean** column is the paper-comparable statistic: the paper's Figure 4 plots the *mean* of the decompositions and its note states the gap to 100% is the unidentified shocks, so its shares are of TOTAL forecast-error variance and are not renormalised over the identified shocks.

| Variable | Group | Mean | Median | 68% band | 90% band |
|---|---|---|---|---|---|
| UK GDP | global | 35.3% | 33.5% | [20.9%, 49.2%] | [12.7%, 66.4%] |
| UK GDP | domestic | 41.7% | 43.9% | [22.7%, 58.2%] | [9.8%, 66.8%] |
| UK GDP | unidentified | 23.0% | 19.6% | [5.8%, 40.6%] | [2.5%, 56.0%] |
| UK CPI | global | 50.0% | 51.4% | [28.4%, 68.6%] | [16.9%, 76.8%] |
| UK CPI | domestic | 26.4% | 27.3% | [13.9%, 37.3%] | [6.3%, 44.5%] |
| UK CPI | unidentified | 23.6% | 19.4% | [6.0%, 42.9%] | [1.9%, 55.0%] |

Paper benchmark: identified global shocks explain roughly ~40% of UK GDP and ~50% of UK CPI variation one year after the shocks. Compare against the **mean** column above, not the renormalised table: on the paper's own definition the global share here is 35.3% of UK GDP and 50.0% of UK CPI. Both posterior bands are wide, so closeness to the paper is weak evidence.

Note on the domestic ranking: the paper's prose says UK monetary policy is the largest domestic contributor, and it publishes no FEVD table. Read approximately off its Figure 4 at one year, monetary policy explains about 20% of UK GDP (UK supply about 10%, UK demand about 9%) and about 9% of UK CPI (UK demand about 14%, UK supply about 5%). Here (posterior means, table below) monetary policy explains 12.0% of UK GDP (UK supply 18.2%, UK demand 11.6%) and 8.6% of UK CPI (UK demand 7.3%, UK supply 10.5%). The clearest open discrepancy is the monetary-policy share of UK GDP, well below the paper's; the read-offs are visual, so treat this as unresolved rather than as a known defect.

## Detailed 1-year FEVD (posterior mean, %)

Per-draw shares averaged over the accepted draws (importance-weighted). Rows sum to 100 without rescaling; this is the statistic the paper's Figure 4 plots.

| Variable | World demand | World energy | World supply | Unident. global | UK demand | UK supply | UK mon. pol. | Unident. UK |
|---|---|---|---|---|---|---|---|---|
| World GDP | 29.1 | 21.1 | 26.8 | 18.8 | 0.9 | 1.2 | 0.9 | 1.3 |
| World CPI | 46.3 | 19.2 | 6.3 | 26.5 | 0.3 | 0.4 | 0.6 | 0.5 |
| Oil price | 23.3 | 30.4 | 23.1 | 20.5 | 0.8 | 0.7 | 0.5 | 0.6 |
| Bank Rate | 25.2 | 6.7 | 6.6 | 14.9 | 15.7 | 10.0 | 10.0 | 10.9 |
| Exch. rate | 5.9 | 10.3 | 4.4 | 8.2 | 17.1 | 17.8 | 15.5 | 20.9 |
| UK CPISA | 26.9 | 16.3 | 6.7 | 16.0 | 7.3 | 10.5 | 8.6 | 7.6 |
| CPI Energy | 23.7 | 18.6 | 0.6 | 15.8 | 8.8 | 10.0 | 10.2 | 12.4 |
| UK GDP | 16.2 | 10.5 | 8.6 | 9.6 | 11.6 | 18.2 | 12.0 | 13.4 |

Figures: fig2_irf_world.png, fig3_irf_uk.png, fig4_fevd.png, fig5_shocks.png, fig6_hist_decomp.png.
