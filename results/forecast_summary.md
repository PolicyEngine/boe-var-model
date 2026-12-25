# Forecast-revision exercise (Section 5)

- Estimation sample 1992Q1–2025Q1; T = 2026Q2, T−1 = 2026Q1; lags 4, horizons 13.
- Posterior draws 6000, accepted 368 (6.1%), importance-weight ESS 168.9.

## P(sign) of the identified shocks at T = 2026Q2 (weighted)

| Shock | P(>0) | P(<0) |
|---|---|---|
| World demand | 0.96 | 0.04 |
| World energy | 0.05 | 0.95 |
| World supply | 0.28 | 0.72 |
| UK demand | 0.14 | 0.86 |
| UK supply | 0.68 | 0.32 |
| UK mon. pol. | 0.71 | 0.29 |

## Composite impulse response (median, YoY)

- YoY CPI inflation: peak effect +0.90 pp at h = 4 quarters after 2026Q2.
- YoY GDP growth: peak effect -0.52 pp at h = 6 quarters after 2026Q2.
- Basis: year-on-year rates here and in figures 1, 8 and 9 are four-quarter log differences (100 × the change in the log level). The simple rate that ONS, the BoE and the OBR publish is higher by about x²/200 (0.04 pp at 2.8%, 0.5 pp at 10%); convert with `forecast.log_to_simple_pct` before comparing.

## Adding-up check (Figure 9 identity)

- forecast_T = pseudo_{T−1} + composite IRF, exact per draw: max abs error across all draws/horizons/variables = 1.94e-11.

Figures: fig1_forecast.png, fig7_shock_distributions.png, fig8_composite_irf.png, fig9_forecast_revision.png.
