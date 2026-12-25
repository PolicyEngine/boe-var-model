"""Build results/evaluation.json from the committed results.

    uv run python scripts/build_evaluation.py           # write the file
    uv run python scripts/build_evaluation.py --check   # exit 1 if it is stale

One row per `boe-svar` check in the evaluation registry of PolicyEngine/macro
(`evaluation/registry.json`). The registry fixes ids, roles and pass rules;
this file supplies values, intervals and benchmarks, and gives no verdicts.
Nothing is estimated here: every value is read from a committed result, and
the bootstrap is integer counting at a fixed seed.

Intervals on band coverage. Forecasts from neighbouring origins share up to
seven of their eight target quarters, so origins are not independent. The
bootstrap is the repository's own (`band_decision_tables.block_bootstrap`,
used in docs/band_decision.md): it resamples blocks of 12 consecutive origins,
longer than the 8-quarter forecast window, and keeps every horizon and
variable of an origin together. 10,000 replications, percentile interval.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import band_decision_tables as bands  # noqa: E402
import run_coverage_evaluation as cov  # noqa: E402

from boe_var.identification import (  # noqa: E402
    SIGN_RESTRICTIONS,
    VARIABLES,
    ZERO_RESTRICTIONS,
)

RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "evaluation.json")
BLOCK = 12
REPS = 10_000
PAPER_URL = ("https://www.bankofengland.co.uk/-/media/boe/files/"
             "macro-technical-paper/2025/"
             "a-structural-var-model-for-the-uk-economy.pdf")
PAPER = ("Brignone and Piffer (2025), A structural VAR model for the UK "
         "economy, Bank of England Macro Technical Paper No. 3")
FEVD_QUOTE = ("explaining around 40% of variation in real GDP variation and "
              "50% of CPI variation")
DOMESTIC_QUOTE = "around 40% for both CPI and real GDP"
# The day the paper in docs/ was opened and the quote found on the page.
OPENED = "2026-12-24"


def load(name: str) -> dict:
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def benchmark(kind="none", value=None, source=None, **extra) -> dict:
    row = {"kind": kind, "value": value, "low": None, "high": None,
           "source": source, "locator": None, "url": None, "quote": None,
           "opened": None, "approx": False}
    return row | extra


def inside_arrays(by_origin: dict) -> dict:
    """Inside-the-band indicators, (origins, horizons, variables)."""
    s90 = np.asarray(by_origin["stretch"]["90"], dtype=float)
    s68 = np.asarray(by_origin["stretch"]["68"], dtype=float)
    return {
        "raw90": (s90 <= 1).astype(float),
        "raw68": (s68 <= 1).astype(float),
        "split90": bands.rolled(s90, 90, cov._scale_factor),
    }


def coverage_interval(inside: np.ndarray, block: int = BLOCK) -> list[float]:
    _, ci = bands.block_bootstrap(inside, block, reps=REPS)
    return [round(float(v), 4) for v in ci]


def group_share(summary: str, variable: str, group: str = "global") -> dict:
    """Mean and 90% band of a FEVD group share from results/summary.md."""
    pct = r"([\d.]+)%"
    m = re.search(
        rf"^\| {re.escape(variable)} \| {group} \| {pct} \| {pct} \| "
        rf"\[{pct}, {pct}\] \| \[{pct}, {pct}\] \|$", summary, re.M)
    if m is None:
        raise ValueError(f"no {group} share of {variable} in summary.md")
    v = [round(float(x) / 100, 4) for x in m.groups()]
    return {"mean": v[0], "band90": [v[4], v[5]]}


def restrictions_met(irf: dict) -> tuple[int, int]:
    """Impact restrictions on the identified shocks that the committed
    responses satisfy: (met, imposed). A zero counts when all quantiles are
    zero, a sign when the whole 90% set has it."""
    met = total = 0
    for shock, cells in irf["irf"].items():
        for i in ZERO_RESTRICTIONS[shock]:
            c = cells[VARIABLES[i]]
            total += 1
            met += all(abs(c[k][0]) < 1e-8 for k in ("lo90", "median", "hi90"))
        for i, sign in SIGN_RESTRICTIONS[shock]:
            c = cells[VARIABLES[i]]
            total += 1
            met += sign * c["lo90"][0] > 0 and sign * c["hi90"][0] > 0
    return int(met), total


def build() -> dict:
    coverage = load("coverage_evaluation.json")
    by_origin = load("coverage_by_origin.json")
    rolling = load("rolling_evaluation.json")
    irf = load("irf_reference.json")
    with open(os.path.join(RESULTS, "summary.md")) as f:
        summary = f.read()

    rows = rolling["production_spec"]["horizons"]
    ratios = np.array([list(r["relative_rmse_vs_drift_by_variable"].values())
                       for r in rows])
    qs = np.array([list(r["dm_pvalue_vs_drift_by_variable_fdr_q"].values())
                   for r in rows], dtype=float)
    passing = int(((ratios < 1) & (qs < 0.05)).sum())

    inside = inside_arrays(by_origin)
    holdout = coverage["calibration_holdout"]["production_spec"]
    committed = {"raw90": holdout["90"]["raw"]["mean"],
                 "raw68": holdout["68"]["raw"]["mean"],
                 "split90": holdout["90"]["rolling_origin_calibrated"]["mean"]}
    for key, value in committed.items():
        if abs(float(np.nanmean(inside[key])) - value) > 6e-5:
            raise SystemExit(f"coverage_by_origin.json does not average to "
                             f"coverage_evaluation.json for {key}")
    scored = holdout["90"]["rolling_origin_scored_origins_by_horizon"]

    factors = [v for h in
               coverage["band_scale_factors"]["production_spec"]["90"].values()
               for v in h.values() if v is not None]
    met, imposed = restrictions_met(irf)
    comparison = irf["paper_comparison"]
    n_origins = len(by_origin["origins"])
    window = (f"{n_origins} forecast origins, {by_origin['origins'][0]} to "
              f"{by_origin['origins'][-1]}, 8 variables, 1 to 8 quarters "
              "ahead, on series levels, published specification")
    boot = (f"Interval: bootstrap over blocks of {BLOCK} consecutive origins, "
            "longer than the 8-quarter forecast window, so overlapping "
            f"forecasts stay together. {n_origins} origins hold only about "
            f"{n_origins // BLOCK} such blocks, so the interval is "
            "approximate.")

    def row(id_, role, value, unit, bench, path, test, note, interval=None,
            **extra):
        return {"id": id_, "role": role, "value": value, "unit": unit,
                "interval": interval, "benchmark": bench,
                "evidence": {"path": path, "test": test}, "note": note} | extra

    def coverage_row(id_, key, level, note):
        return row(
            id_, "held_out", committed[key], "share",
            benchmark("nominal", level, "Nominal level of the band"),
            "results/coverage_by_origin.json",
            "tests/test_evaluation_json.py::"
            "test_coverage_intervals_keep_blocks_of_origins_together",
            f"{note} {boot} Uses final revised data, not real-time data.",
            interval=coverage_interval(inside[key]))

    def fevd_row(id_, variable, value, extra=""):
        s = group_share(summary, variable)
        return row(
            id_, "held_out", s["mean"], "share",
            benchmark("point", value, PAPER,
                      locator="Section 3.2, p. 15 (PDF page 17)",
                      url=PAPER_URL, quote=FEVD_QUOTE, opened=OPENED),
            "results/summary.md",
            "tests/test_evaluation_json.py::"
            "test_fevd_shares_are_the_committed_posterior_means",
            "Posterior mean share of the 4-quarter-ahead forecast-error "
            "variance due to the world demand, energy and supply shocks. The "
            "paper gives a rounded share one year after the shocks and calls "
            "the last two world supply-side shocks. Variance shares do not "
            "depend on shock size. The interval is the 90% posterior band, "
            "not a sampling interval. It is wide, so a close mean is weak "
            "evidence. World GDP and CPI are proxies for unpublished Bank "
            "series, and the sample ends in 2025Q1, not 2023Q2. The tolerance of "
            "5 points either side is ours; the paper gives none." + extra,
            interval=s["band90"])

    def domestic_row(id_, variable):
        s = group_share(summary, variable, "domestic")
        return row(
            id_, "held_out", s["mean"], "share",
            benchmark("point", 0.40, PAPER,
                      locator="Section 3.2, p. 15 (PDF page 17)",
                      url=PAPER_URL, quote=DOMESTIC_QUOTE, opened=OPENED),
            "results/summary.md",
            "tests/test_evaluation_json.py::"
            "test_fevd_shares_are_the_committed_posterior_means",
            "Posterior mean share of the 4-quarter-ahead forecast-error "
            "variance due to the UK demand, supply and monetary policy "
            "shocks. From the same paragraph of the paper as the global "
            "shares, and added on 25 December 2026 with its value known. The "
            "global, domestic and unidentified shares sum to one, so this "
            "is not independent of the global row. The interval is the 90% "
            "posterior band, not a sampling interval. The tolerance of 5 "
            "points either side is ours, as for the global shares; the paper "
            "gives none.", interval=s["band90"])

    # docs/decisions.md, 18 November 2026, item 1; results/summary.md at
    # 710eed5 and its parent.
    cpi_history = (
        " This share was 41.5%, outside the tolerance, until the world CPI "
        "proxy was seasonally adjusted (data of 17 November 2026, PR #34); it "
        "was then 52.0%. The reason recorded for that change was a test for "
        "seasonality, not closeness to the paper. Both figures predate later "
        "corrections to the importance weights and the prior.")

    checks = [
        row("rmse_vs_random_walk", "held_out", passing,
            f"forecasts out of {ratios.size}",
            benchmark("nominal", 32,
                      "Random walk with drift, same origins and targets",
                      locator="64 forecasts: 8 variables, 1 to 8 quarters "
                              "ahead"),
            "results/rolling_evaluation.json",
            "tests/test_evaluation_json.py::"
            "test_no_forecast_beats_the_drifting_random_walk_after_adjustment",
            "Counts forecasts with an RMSE ratio below 1 and a "
            "Benjamini-Hochberg q below 0.05. "
            f"{int((ratios < 1).sum())} of {ratios.size} ratios are below 1, "
            f"with a median of {np.median(ratios):.3f}, but the smallest q "
            f"is {np.nanmin(qs):.3f}, so none of the gains is statistically "
            "distinguishable from zero. Published specification, "
            f"{rows[0]['n_origins']} origins, final revised data."),
        coverage_row("coverage_90_raw", "raw90", 0.90, f"Raw band. {window}."),
        coverage_row(
            "coverage_68_raw", "raw68", 0.68,
            f"Raw band. {window}. The interval is wide: it also contains "
            "coverage well below 68%."),
        coverage_row(
            "coverage_90_split_sample", "split90", 0.90,
            "Band widened by a factor fitted only to outturns already "
            f"observed at each origin, so it is held out. {window}; "
            f"{min(scored.values())} to {max(scored.values())} origins are "
            "scored per horizon after a 12-origin start-up. The interval is "
            "too wide to show that the correction works."),
        row("band_factor_full_sample", "calibration_target",
            round(float(np.mean(factors)), 4), "multiple of band half-width",
            benchmark(), "results/coverage_evaluation.json",
            "tests/test_evaluation_json.py::"
            "test_band_factor_is_the_mean_of_the_committed_factors",
            "Mean of the 90% band factors over 8 variables and 8 horizons "
            f"({min(factors):.2f} to {max(factors):.2f}). Each factor is "
            "fitted to past forecast errors on all origins, so coverage "
            "after applying it on the same origins is not a test."),
        fevd_row("fevd_global_share_uk_gdp", "UK GDP", 0.40),
        fevd_row("fevd_global_share_uk_cpi", "UK CPI", 0.50, cpi_history),
        domestic_row("fevd_domestic_share_uk_gdp", "UK GDP"),
        domestic_row("fevd_domestic_share_uk_cpi", "UK CPI"),
        row("irf_medians_vs_paper", "figure_read",
            comparison["share_inside_90"], "share",
            benchmark(source=PAPER, locator="Figures 2 and 3", url=PAPER_URL,
                      opened=OPENED, approx=True),
            "results/irf_reference.json",
            "tests/test_irf_benchmark.py",
            f"Share of {comparison['points']} points (6 shocks, 8 variables, "
            "quarters 0 to 20) where the paper's median is inside this "
            "model's 90% set. Both are responses in levels to a "
            "one-standard-deviation shock. The paper's medians were read "
            "from the figures, so there is no verdict. The share rises when "
            "this model's sets widen, so it is not a measure of accuracy. "
            f"Medians agree in sign at {comparison['share_sign_agrees']:.0%} "
            "of points."),
        row("sign_zero_restrictions", "by_construction",
            round(met / imposed, 4), "share", benchmark(),
            "results/irf_reference.json",
            "tests/test_validation.py::"
            "test_sign_restrictions_hold_exactly_on_every_accepted_draw",
            f"{met} of {imposed} impact restrictions on the six identified "
            "shocks hold in the committed responses. Draws that break one "
            "are discarded, so this checks the code and says nothing about "
            "whether the restrictions are right."),
    ]
    return {
        "schema": 1,
        "model_id": "boe-svar",
        "generator": "scripts/build_evaluation.py",
        "data_vintage": f"data to {coverage['sample']['end']} "
                        "(data/boe_var_data.csv)",
        "checks": checks,
    }


def render() -> str:
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="compare with the committed file, write nothing")
    args = ap.parse_args()
    text = render()
    if args.check:
        with open(OUT, encoding="utf-8") as f:
            if f.read() != text:
                raise SystemExit("results/evaluation.json is stale: run "
                                 "scripts/build_evaluation.py and commit it")
        print("results/evaluation.json is up to date")
        return
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
