# Replication summary

- Posterior draws: 10000; accepted identified draws: 731 (acceptance rate 7.3%); lags: 4; seed: 20260812.
- Importance-weight effective sample size (ESS): 302.4.
- Sample: 1992Q1–2025Q1 (133 quarters).
- Hyperparameters: lam = 0.2000, mu = 1.0000, theta = 1.0000.

## FEVD at the 1-year horizon (4-quarter-ahead forecast error)

Sum of the per-shock posterior medians, renormalised to 100%. This is the historical presentation and is kept for continuity, but the median of a sum is not the sum of medians -- see the posterior table below for the group share formed on each draw.

| Variable | Identified global | Identified domestic | Unidentified |
|---|---|---|---|
| UK GDP | 41.4% | 35.0% | 23.6% |
| UK CPI | 54.8% | 20.7% | 24.4% |

### Posterior of the group share (formed per draw)

The same 4-quarter-ahead shares, but summed over each group **on every accepted draw** before quantiles are taken. This is the quantity the ~40% / ~50% claim is about and it comes with a band; the point estimates differ from the table above because the median of a sum is not the sum of medians.

The **mean** column is the paper-comparable statistic: the paper's Figure 4 plots the *mean* of the decompositions and its note states the gap to 100% is the unidentified shocks, so its shares are of TOTAL forecast-error variance and are not renormalised over the identified shocks.

| Variable | Group | Mean | Median | 68% band | 90% band |
|---|---|---|---|---|---|
| UK GDP | global | 36.8% | 37.2% | [22.3%, 49.8%] | [13.4%, 63.0%] |
| UK GDP | domestic | 39.1% | 41.4% | [20.8%, 55.0%] | [9.4%, 62.8%] |
| UK GDP | unidentified | 24.2% | 20.1% | [6.4%, 41.9%] | [1.8%, 61.5%] |
| UK CPI | global | 49.9% | 50.6% | [32.6%, 65.8%] | [21.7%, 78.6%] |
| UK CPI | domestic | 25.3% | 24.9% | [11.4%, 37.7%] | [5.1%, 45.0%] |
| UK CPI | unidentified | 24.8% | 20.9% | [7.3%, 42.8%] | [2.6%, 58.0%] |

Paper benchmark: identified global shocks explain roughly ~40% of UK GDP and ~50% of UK CPI variation one year after the shocks. Compare against the **mean** column above, not the renormalised table: on the paper's own definition the global share here is 36.8% of UK GDP and 49.9% of UK CPI. Both posterior bands are wide, so closeness to the paper is weak evidence.

Note on the domestic ranking: the paper's prose says UK monetary policy is the largest domestic contributor, and it publishes no FEVD table. Read approximately off its Figure 4 at one year, monetary policy explains about 20% of UK GDP (UK supply about 10%, UK demand about 9%) and about 9% of UK CPI (UK demand about 14%, UK supply about 5%). Here (posterior means, table below) monetary policy explains 11.5% of UK GDP (UK supply 15.0%, UK demand 12.6%) and 7.2% of UK CPI (UK demand 6.4%, UK supply 11.6%). The clearest open discrepancy is the monetary-policy share of UK GDP, well below the paper's; the read-offs are visual, so treat this as unresolved rather than as a known defect.

## Detailed 1-year FEVD (posterior mean, %)

Per-draw shares averaged over the accepted draws (importance-weighted). Rows sum to 100 without rescaling; this is the statistic the paper's Figure 4 plots.

| Variable | World demand | World energy | World supply | Unident. global | UK demand | UK supply | UK mon. pol. | Unident. UK |
|---|---|---|---|---|---|---|---|---|
| World GDP | 33.1 | 23.9 | 23.5 | 18.3 | 0.3 | 0.3 | 0.3 | 0.4 |
| World CPI | 46.0 | 23.9 | 6.3 | 22.6 | 0.2 | 0.3 | 0.3 | 0.3 |
| Oil price | 20.8 | 32.8 | 26.3 | 19.1 | 0.3 | 0.2 | 0.2 | 0.3 |
| Bank Rate | 24.1 | 7.3 | 6.6 | 15.3 | 16.6 | 10.2 | 9.5 | 10.4 |
| Exch. rate | 5.9 | 8.9 | 4.3 | 7.7 | 18.5 | 17.0 | 18.2 | 19.3 |
| UK CPISA | 24.7 | 17.4 | 7.9 | 15.0 | 6.4 | 11.6 | 7.2 | 9.8 |
| CPI Energy | 22.0 | 19.0 | 0.3 | 12.7 | 8.4 | 13.1 | 11.9 | 12.7 |
| UK GDP | 17.3 | 11.8 | 7.6 | 10.3 | 12.6 | 15.0 | 11.5 | 13.9 |

Figures: fig2_irf_world.png, fig3_irf_uk.png, fig4_fevd.png, fig5_shocks.png, fig6_hist_decomp.png.
