# Data for the BoE SVAR replication

Build with `python scripts/download_data.py` (conda env `python313`). Raw source
files are cached in `data/raw/`; delete a file to force a fresh download. The
final dataset is `data/boe_var_data.csv`: one row per quarter (`quarter` column,
e.g. `1992Q1`), variables already transformed — **100·log of the level for every
column except `bank_rate`, which is the level in percent**.

Coverage: 1992Q1–2026Q3, 139 quarters, no NaNs (the estimation window
1992Q1–2025Q3 is complete). The binding start is FRED's Brent series
`POILBREUSDQ`, which begins 1992Q1.

## Series and sources

| Column | Description | Source | Series code(s) |
|---|---|---|---|
| `uk_gdp` | UK real GDP, chained volume, SA, £m | ONS (UKEA) | `ABMI` — https://www.ons.gov.uk/generator?format=csv&uri=/economy/grossdomesticproductgdp/timeseries/abmi/ukea |
| `cpisa` | UK CPI, seasonally adjusted (see note) | ONS (MM23) | `D7BT` (CPI all items, NSA, 2015=100) — https://www.ons.gov.uk/generator?format=csv&uri=/economy/inflationandpriceindices/timeseries/d7bt/mm23 |
| `cpi_energy` | UK CPI energy (see note) | ONS (MM23) | `D7CH` (CPI 04.5 electricity, gas & other fuels), `D7EC` (CPI 07.2.2 fuels & lubricants) |
| `bank_rate` | Bank Rate, quarterly average, % | BoE IADB | `IUQABEDR` — https://www.bankofengland.co.uk/boeapps/iadb/fromshowcolumns.asp?csv.x=yes&Datefrom=01/Jan/1988&Dateto=01/Jan/2027&SeriesCodes=IUQABEDR,XUQABK67,XUQAUSS&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N |
| `eri` | Sterling broad effective exchange-rate index, quarterly avg | BoE IADB | `XUQABK67` (same URL) |
| `oil_price` | Real Brent price in sterling (see note) | FRED + BoE | `POILBREUSDQ` (Brent, USD/bbl, IMF via FRED) — https://fred.stlouisfed.org/graph/fredgraph.csv?id=POILBREUSDQ ; `XUQAUSS` (USD per GBP, quarterly avg, BoE) |
| `world_gdp` | UK-trade-weighted world real GDP proxy (see note) | FRED | `GDPC1` (US real GDP), `CLVMNACSCAB1GQEA19` (Euro Area 19 real GDP, 1995Q1–), `CLVMNACSCAB1GQDE` (Germany real GDP, used for backcasting), `JPNRGDPEXP` (Japan real GDP, 1994Q1–), `RGDPNACNA666NRUG` (China real GDP at constant national prices, annual, Penn World Table via FRED, interpolated to quarterly) |
| `world_cpi` | UK-trade-weighted world CPI proxy (see note) | FRED | `CPALTT01USQ661S` (US CPI, SA; OECD MEI series discontinued after 2025Q1, spliced forward with BLS `CPIAUCSL` growth), `CP0000EZ19M086NEST` (EA19 HICP all items, monthly, Dec 1996–), `DEUCPIALLMINMEI` (Germany CPI, used for backcasting), `CPALTT01JPQ661S` (Japan CPI, quarterly, ends 2021Q2, extended with `FPCPITOTLZGJPN` World Bank annual inflation), `CHNCPIALLMINMEI` (China CPI, monthly, 1993M1–) |

## Construction notes and caveats

The two world series are proxies. `docs/world_proxies.md` lists each leg, its
source, why it was chosen, how the GDP proxy compares with the Bank's
published figures, and which closer published series exist.

- **UK CPI SA (`cpisa`)**: ONS does not publish a seasonally adjusted CPI (the
  Bank's paper uses an internal SA series). We take monthly `D7BT` (NSA),
  average to quarterly, then apply a simple multiplicative classical seasonal
  adjustment (ratio-to-2×4-centered-moving-average, constant quarterly factors
  normalised to mean 1). No X-13; quarterly CPI seasonality is small, but this
  is an approximation to the Bank's CPISA.
- **UK CPI energy (`cpi_energy`)**: no single published CPI "energy" special
  aggregate is downloadable via the ONS API, so we combine CPI division 04.5
  (electricity, gas and other fuels, `D7CH`) and class 07.2.2 (fuels and
  lubricants, `D7EC`) with equal (0.5/0.5) weights via chained weighted log
  growth (base 100 at the first common quarter). CPI weights of the two groups
  are of similar magnitude historically; the exact ONS/BoE energy aggregate
  uses time-varying expenditure weights. Series is NSA.
- **Real oil price (`oil_price`)**: Brent USD/bbl (quarterly average,
  `POILBREUSDQ`) divided by the quarterly-average USD/GBP rate (`XUQAUSS`,
  USD per £1) to get £/bbl, then deflated by our `cpisa` index (×100). Level is
  therefore an index-like real price; only 100·log enters the VAR, so the
  normalisation is irrelevant for the model.
- **Bank Rate**: `IUQABEDR` is the quarterly average of the official Bank Rate.
- **World GDP proxy (`world_gdp`)**: the paper uses the Bank's internal
  UK-trade-weighted world GDP. We proxy it with a chained aggregate of US,
  Euro Area, Japan and China real GDP using approximate UK trade shares
  (goods + services) in three eras, chosen to capture China's rise:

  | Era | EA | US | Japan | China |
  |---|---|---|---|---|
  | 1992Q1–1999Q4 | 0.50 | 0.17 | 0.04 | 0.01 |
  | 2000Q1–2009Q4 | 0.48 | 0.16 | 0.03 | 0.05 |
  | 2010Q1–2026Q3 | 0.45 | 0.16 | 0.02 | 0.07 |

  These are raw shares of total UK trade, informed by ONS Pink Book /
  UK trade statistics and the IMF Direction of Trade Statistics literature
  (EU/euro area ≈45–50% of UK trade throughout; US ≈15–18%; China ≈1% in the
  1990s rising to ≈7% by the 2010s; Japan declining from ≈4% to ≈2%). We
  could not use an official downloadable trade-share series (the ONS Pink
  Book partner tables are not available via the simple time-series API, and
  the OECD/IMF DOTS APIs are not reachable from this build environment), so
  these static era weights are a documented approximation. In each quarter
  the weights are **renormalised over the countries with data** (they cover
  ~0.70–0.72 of UK trade; the remainder — rest of world — is implicitly
  assumed to grow at the weighted average of the included countries).
  Country coverage details: EA19 GDP starts 1995Q1 and is backcast using
  German real GDP growth (`CLVMNACSCAB1GQDE`); Japan GDP (`JPNRGDPEXP`)
  starts 1994Q1, so Japan drops out (weights renormalised) before then;
  China real GDP is the Penn World Table annual series `RGDPNACNA666NRUG`
  (constant national prices), converted to quarterly by log-linear
  interpolation of annual values placed at mid-year — no direct quarterly
  Chinese real GDP is available on FRED since the OECD series
  (`NAEXKP01CNQ189S` etc.) were discontinued. The PWT series ends in 2023,
  so China drops out of the GDP aggregate (weights renormalised over
  US/EA/JP) from 2023Q3 onwards. Interpolation smooths China's quarterly
  profile; its contribution is mainly to trend growth.
- **World CPI proxy (`world_cpi`)**: same era trade weights applied to US CPI
  (SA, `CPALTT01USQ661S`), EA19 HICP (`CP0000EZ19M086NEST`, monthly NSA,
  averaged to quarterly, backcast by month before December 1996 using German
  CPI `DEUCPIALLMINMEI`), Japan CPI (`CPALTT01JPQ661S`, quarterly SA; the OECD
  series ends 2021Q2, after which it is extended with constant within-year
  quarterly growth implied by World Bank annual average inflation
  `FPCPITOTLZGJPN` — an approximation with a flat within-year profile) and
  China CPI (`CHNCPIALLMINMEI`, monthly, starts 1993M1; China drops out of
  the CPI aggregate, weights renormalised, before 1993Q2 and from 2025Q2). The EA/DE legs
  are not seasonally adjusted at source, and their seasonal pattern is not
  mild: quarterly log growth of the aggregate had seasonal means of about
  -0.2/+0.4/-0.3/0.0 points, the Q2 effect rose from about +0.1 (1993-2004)
  to +0.6 (since 2015), and the VAR did not absorb it (world CPI residuals
  F about 12, p < 0.001). Since 17 Nov 2026 the aggregate is therefore
  seasonally adjusted with time-varying factors (`seasonal_adjust_tv` in
  `scripts/download_data.py`: centred 11-year moving averages of each
  quarter's detrended log growth, applied to the final sample). It changes
  year-on-year world CPI inflation by at most 0.09pp (RMS 0.02pp). The
  unadjusted aggregate is kept in `data/boe_var_data_world_cpi_nsa.csv`.
  The filter is two-sided, so end-point factors revise as data arrive and
  the rolling evaluations see a little look-ahead in this series. Adjusting
  the EA and German legs at source (SA HICP) is a separate, open question
  (`docs/decisions.md`, 27 December 2026).
- **Full quarters only**: a monthly series gives a quarterly value only when
  all three months exist (`full_quarters`). A part quarter at either end is
  dropped; one inside the sample stays missing, so growth is never taken
  across a gap as if it were one quarter. This applies to the UK CPI and
  energy series too, where it changes nothing. In world CPI it matters in
  three places:
  - *Euro area, 1996Q4.* HICP starts in December 1996. October and November
    1996 are that value taken back at German monthly growth.
  - ***United States, October 2025: interpolated, never published.***
    `CPIAUCSL` is blank for that month. We use 324.654, the log midpoint of
    September (324.245) and November (325.063). It is the only invented
    monthly value in the dataset, it is named in `US_CPI_UNPUBLISHED`, and
    no other gap is filled.
  - *China, 2025Q2.* Only April is published, so China leaves from 2025Q2,
    not 2025Q3.
- **Aggregation method**: the aggregate index is built as exp(cumulative sum
  of weight-averaged quarterly log growth rates), i.e. a Divisia-style chain
  index with era-varying weights renormalised each quarter over available
  components, rebased so the 2015 average = 100. Mixed source units/bases are
  therefore irrelevant; only 100·log enters the VAR.
- **v1 comparison file**: `data/boe_var_data_v1_us_ea_only.csv` keeps the
  previous two-country proxies (US 2/7 + EA 5/7 fixed weights, same chain
  method) as `world_gdp`/`world_cpi` in 100·log form for comparison. The new
  aggregates are highly correlated with v1 (levels ≈0.996/1.000, quarterly
  growth ≈0.998 for GDP; for CPI ≈0.989 before the seasonal adjustment and
  ≈0.80 after it, because v1 is unadjusted) but the new world GDP grows visibly faster
  over 2000–2010 (China) and the new world CPI slightly slower (Japanese
  deflation, low Chinese inflation).
- Sample restricted to 1990Q1–2026Q3 then rows with any NaN dropped; the
  binding start is 1992Q1 (start of FRED `POILBREUSDQ`). The script asserts that
  every quarter from 1992Q1 to 2026Q3 is complete.

## Vintage of the current build (2026Q3 data edge, 27 Dec 2026)

Downloaded 2026-12-27 by `scripts/download_data.py`.

| Source | Series | Release / vintage | Last observation |
|---|---|---|---|
| ONS UKEA (Quarterly national accounts) | ABMI | 22-12-2026 (next 25 Mar 2027) | 2026Q3 |
| ONS MM23 (CPI, November 2026) | D7BT, D7CH, D7EC | 16-12-2026 (next 20 Jan 2027) | 2026 Nov |
| ONS LMS | MGSX (satellite, `src/boe_var/_data/uk_unemployment_mgsx.csv`) | 15-12-2026 | 2026Q3 |
| BoE IADB | IUQABEDR, XUQABK67, XUQAUSS | downloaded 2026-12-27 | 2026Q3 |
| FRED | POILBREUSDQ, GDPC1, CLVMNACSCAB1GQEA19, CLVMNACSCAB1GQDE, JPNRGDPEXP | downloaded 2026-12-27 | 2026Q3 |
| FRED | CP0000EZ19M086NEST, CPIAUCSL | downloaded 2026-12-27 | 2026 Nov |
| FRED | RGDPNACNA666NRUG (China GDP, PWT) | downloaded 2026-12-27 | 2023 |
| FRED | CHNCPIALLMINMEI | downloaded 2026-12-27 | 2025 Apr |
| FRED | CPALTT01JPQ661S / FPCPITOTLZGJPN | downloaded 2026-12-27 | 2021Q2 / 2025 |

**The dataset it replaces is kept** in `data/vintages/2026-12-24/`. Against it,
quarterly growth of `uk_gdp` is revised by at most 0.07 points (2025Q4), of
`world_cpi` by 0.02 and of `world_gdp` by 0.01. The other five columns keep
their history. As before, China leaves world CPI from 2025Q2 and Japan after
2025Q4, and China leaves world GDP from 2023Q3.

**Adding a quarter takes a code change, on purpose.** Move `SAMPLE_END` in
`scripts/download_data.py` by hand, once every series has the new quarter; the
build stops if one does not. From 2027Q1 also extend `TRADE_WEIGHT_ERAS`. The
build does not stop there: it carries the 2010Q1–2026Q4 weights forward.

## The build before it (2026Q2 data edge, rebuilt 24 Dec 2026)

The rebuild of 24 December 2026 used the cached raw files of 6 November, with
no download. The code before the change, run on those files, reproduces the
dataset before the change to 0.000001. So the rule is the only thing that
moved. Only `world_cpi` changes: quarterly growth moves by 0.13 points in
1997Q1, 0.11 in 2025Q2, and 0.03 or less elsewhere. Every level moves, by at most
0.15 points, because the series is a cumulated index and its seasonal filter
spreads a change over several years.

**The dataset before the change is kept** in `data/vintages/2026-11-17/`.
`data/vintages/world_cpi_rule_comparison.csv` lists all 138 quarters under
both versions of the rule that were considered (`docs/decisions.md`).

Downloaded 2026-11-06 by `scripts/download_data.py`. Release dates are those
printed in each ONS CSV header; BoE and FRED give no release stamp, so the
download date and last observation are recorded instead.

| Source | Series | Release / vintage | Last observation |
|---|---|---|---|
| ONS UKEA (Quarterly national accounts) | ABMI | 30-09-2026 (next 22 Dec 2026) | 2026Q2 |
| ONS MM23 (CPI, September 2026) | D7BT, D7CH, D7EC | 21-10-2026 (next 18 Nov 2026) | 2026 Sep |
| ONS LMS | MGSX (satellite, `src/boe_var/_data/uk_unemployment_mgsx.csv`) | 20-10-2026 | 2026Q2 |
| BoE IADB | IUQABEDR, XUQABK67, XUQAUSS | downloaded 2026-11-06 | 2026Q3 |
| FRED | POILBREUSDQ | downloaded 2026-11-06 | 2026Q3 |
| FRED | GDPC1 | downloaded 2026-11-06 | 2026Q3 |
| FRED | CLVMNACSCAB1GQEA19, CLVMNACSCAB1GQDE, JPNRGDPEXP | downloaded 2026-11-06 | 2026Q2 |
| FRED | CP0000EZ19M086NEST, CPIAUCSL | downloaded 2026-11-06 | 2026 Sep |
| FRED | RGDPNACNA666NRUG (China GDP, PWT) | downloaded 2026-11-06 | 2023 |
| FRED | CHNCPIALLMINMEI | downloaded 2026-11-06 | 2025 Apr |
| FRED | CPALTT01JPQ661S / FPCPITOTLZGJPN | downloaded 2026-11-06 | 2021Q2 / 2025 |

The binding edge is 2026Q2: euro-area and Japanese GDP end there (UK GDP
2026Q2 is the ONS quarterly national accounts of 30 Sep 2026). That build
capped the sample at 2026Q2 even though some series reached 2026Q3.

Revisions against the 2026Q1 build: ONS Blue Book 2026 (in the 30 Sep QNA)
revised `uk_gdp` (largest change to a quarterly growth rate 0.18 log points;
level 2.8 to 4.3 log points higher over 1992Q1-2026Q1) and `world_gdp`
moved through FRED revisions (largest growth change 0.14 log points). All
other columns move by at most 0.003 log points in growth. As before, Japan
drops out of world CPI after 2025Q4 (annual WB inflation ends in 2025) and
China drops out of world CPI after 2025Q1; weights are renormalised.

## External records (19 Nov 2026)

`data/external/` holds append-only records used for comparison and scoring,
not for estimation: the November 2026 MPR Table 3.B, the first 2026Q3 UK
outturns, the ECB's seasonally adjusted euro-area HICP with its unadjusted
counterpart, and the stored 2026Q3 forecasts. Sources, release dates and file
hashes are in `data/external/README.md`.
