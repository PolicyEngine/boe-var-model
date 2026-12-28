# Sense-check against the BoE paper

27 December 2026, at the committed run (`results/summary.md`: 10,000
posterior draws, 576 accepted, ESS 220.8; data to 2026Q3, estimation
1992Q1–2025Q3; world CPI seasonally adjusted, see `data/README.md`).
The numbers were updated on 27 December 2026 for the 2026Q3 data. No verdict
changed. The last change of a verdict was on 25 December, when the lag decay of
the prior was corrected (issue #57, `docs/decisions.md`): the global share of UK
GDP is since then further than 5 points from the paper's.

Comparison is qualitative: the paper publishes figures, not tables, so
paper values below are approximate read-offs from its Figures 2–6
(PDF pp. 10–18).

## What matches

| Check | Result |
|---|---|
| Identification (Table 2) | `identification.py` matches every zero and sign; exchange rate unrestricted |
| Fig 2–3 signs | All restricted signs hold; oil price rises after a world supply shock (the paper's unrestricted check) |
| Fig 2–3 magnitudes | Same order as the paper: monetary-policy shock moves Bank Rate about 8bp on impact (paper about 8–10bp); UK supply raises GDP about 0.2 (paper 0.2–0.3); world energy moves UK GDP about 0.50 at h20 (paper about 0.5). Medians of the weighted IRFs, checked 27 Dec |
| Fig 5 episodes | 2008–09 world demand collapse, 2022 contractionary energy shocks, monetary loosening in 2022 then tightening in 2023, muted 2020–21 shocks (Covid dummies) |
| Fig 6 | Dated axis; Covid-dummy contribution shown as its own (black) component, as in the paper |

## What does not match (open)

| Item | Here | Paper | Note |
|---|---|---|---|
| UK GDP global share, 1 year | 34.8% (posterior mean; 68% band 21–49%) | about 40% | Fails the 5-point check, narrowly. Over 256 seeds on the 2026Q2 data the mean is 34.9%. It was 37.7% before issue #57 |
| UK CPI global share, 1 year | 49.5% (68% band 31–68%) | about 50% | Close on the mean; over 256 seeds on the 2026Q2 data it is 51.1%; the band is wide |
| UK CPI domestic share, 1 year | 25.7% | about 40% | Well below the paper |
| Monetary policy share of UK GDP, 1 year | 10.0% | about 20% (largest domestic) | The clearest open discrepancy; here UK supply (19.6%) and UK demand (11.6%) are both larger |
| Monetary-policy shock, GDP response | −0.12 on impact, persisting: about −0.12 at h8 and at h20 | −0.12 on impact, fading to −0.07 by h20 | Close on impact; the paper's response fades and the level effect here does not (unit root, `README.md` Known failures). The 68% band includes zero from two quarters on. Medians from `results/irf_vs_paper.md` |
| Monetary-policy shock, CPI at h20 | about −0.30 | about −0.4 | Smaller here; closer than before issue #57 (−0.21) |
| World supply → UK GDP median | +0.09 to +0.14 early, crosses zero around h12 | stays positive (+0.1 to +0.2) | Bands cover the paper's path |

Candidate explanations, none tested: the proxy world GDP and CPI series
(the Bank's UK-trade-weighted series are unpublished), the 2026Q3 data
vintage against the paper's August 2024 one, and the prior settings
(`docs/methodology.md` section 7).

## Bands

The paper uses 10,000 accepted draws; this run has 576 (ESS 221), so the
plotted bands carry more Monte Carlo noise than the paper's.
