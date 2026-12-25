# Forecast-revision exercise (Section 5)

- Estimation sample 1992Q1–2025Q1; T = 2026Q2, T−1 = 2026Q1; lags 4, horizons 13.
- Posterior draws 6000, accepted 373 (6.2%), importance-weight ESS 149.3.

## P(sign) of the identified shocks at T = 2026Q2 (weighted)

| Shock | P(>0) | P(<0) |
|---|---|---|
| World demand | 0.92 | 0.08 |
| World energy | 0.08 | 0.92 |
| World supply | 0.30 | 0.70 |
| UK demand | 0.21 | 0.79 |
| UK supply | 0.69 | 0.31 |
| UK mon. pol. | 0.70 | 0.30 |

## Composite impulse response (median, YoY)

- YoY CPI inflation: peak effect +0.90 pp at h = 4 quarters after 2026Q2.
- YoY GDP growth: peak effect -0.53 pp at h = 6 quarters after 2026Q2.
- Basis: year-on-year rates here and in figures 1, 8 and 9 are four-quarter log differences (100 × the change in the log level). The simple rate that ONS, the BoE and the OBR publish is higher by about x²/200 (0.04 pp at 2.8%, 0.5 pp at 10%); convert with `forecast.log_to_simple_pct` before comparing.

## Adding-up check (Figure 9 identity)

- forecast_T = pseudo_{T−1} + composite IRF, exact per draw: max abs error across all draws/horizons/variables = 2.26e-11.

Figures: fig1_forecast.png, fig7_shock_distributions.png, fig8_composite_irf.png, fig9_forecast_revision.png.
