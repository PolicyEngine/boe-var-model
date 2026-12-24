#!/usr/bin/env python
"""How much the global shocks' variance shares move from seed to seed.

The tests in tests/test_validation.py ask that the identified global shocks'
share of UK GDP and of UK CPI variance, four quarters ahead, is inside a band
around the paper's ~40% and ~50%. This runs the same estimates over many seeds
and records how often they pass, so that a pass is not one lucky seed.

Two statistics, on the tests' sample (1992Q1-2023Q2):

* ``mean``: the group share on each accepted draw, as a share of total
  variance, then the posterior mean. The paper's Figure 4 plots this, and the
  tests use it.
* ``medians``: per-shock medians rescaled to 100%, then added up. Reported
  only. The tests used it before 24 December 2026.

    python scripts/run_global_share_seeds.py --seeds 1 12 --out part-0.json
    python scripts/run_global_share_seeds.py --assemble part-*.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from boe_var import analysis  # noqa: E402
from boe_var.bvar import BVAR  # noqa: E402
from boe_var.data import load_data  # noqa: E402
from boe_var.evaluation import evaluation_code_version  # noqa: E402
from boe_var.identification import identify  # noqa: E402

OUT = os.path.join(ROOT, "results", "global_share_seeds")
VARIABLES = {"uk_gdp": 7, "uk_cpi": 5}
NAMES = {"uk_gdp": "UK GDP", "uk_cpi": "UK CPI"}
# name: (posterior draws, importance weights, band of the test on each share)
RUNS = {
    "pull_request": (40_000, False,
                     {"uk_gdp": (0.30, 0.60), "uk_cpi": (0.30, 0.60)}),
    "nightly": (20_000, True,
                {"uk_gdp": (0.33, 0.58), "uk_cpi": (0.40, 0.60)}),
    "converged": (100_000, True,
                  {"uk_gdp": (0.33, 0.58), "uk_cpi": (0.40, 0.60)}),
}
LABELS = {
    "pull_request": "Pull-request gate: 40,000 draws, no importance weights",
    "nightly": "Nightly check: 20,000 draws, importance weights",
    "converged": "Many draws: 100,000 draws, importance weights",
}


def code_version() -> str:
    return evaluation_code_version(extra_paths=(
        __file__, os.path.join(ROOT, "src", "boe_var", "analysis.py"),
        os.path.join(ROOT, "src", "boe_var", "identification.py")))


def shares(pairs, weights) -> dict:
    """Both statistics for UK GDP and UK CPI, four quarters ahead."""
    world = analysis.WORLD_SHOCKS
    mean = analysis.fevd_group_shares(
        pairs, {"global": world}, quarters_ahead=4,
        weights=weights)["global"]["mean"]
    h = analysis.fevd_horizon_index(4)
    med = analysis.fevd_bands(pairs, h + 1, weights=weights)["median"][:, :, h]
    med = med / med.sum(axis=1, keepdims=True)
    return {name: {"mean": round(float(mean[i]), 5),
                   "medians": round(float(med[i, world].sum()), 5)}
            for name, i in VARIABLES.items()}


def one(seed: int, draws: int, weighted: bool) -> dict:
    """Same model, sample and seeding as tests/conftest.py."""
    df = load_data().loc[pd.Period("1992Q1", "Q"):pd.Period("2023Q2", "Q")]
    covid = pd.period_range("2020Q1", "2021Q2", freq="Q")
    dummies = np.array([[float(q == c) for c in covid] for q in df.index])
    model = BVAR(df.to_numpy(float), lags=4, dummies=dummies,
                 lam=0.2, mu=1.0, theta=1.0)
    kept = identify(model.sample_posterior(draws, seed=seed),
                    rng=np.random.default_rng(seed + 1),
                    compute_weights=weighted)
    w = np.array([t[2] for t in kept], dtype=float)
    return {"seed": seed, "accepted": len(kept)} | shares(
        [(d, B) for d, B, _ in kept], w / w.sum())


def summarise(parts: list[dict]) -> dict:
    if len({p["code_version"] for p in parts}) != 1:
        raise SystemExit("the parts come from different code or data")
    out = {"sample": "1992Q1-2023Q2", "quarters_ahead": 4,
           "code_version": parts[0]["code_version"], "runs": {}}
    for run, (draws, weighted, bands) in RUNS.items():
        rows = sorted((r for p in parts for r in p["runs"].get(run, [])),
                      key=lambda r: r["seed"])
        if len({r["seed"] for r in rows}) != len(rows) or not rows:
            raise SystemExit(f"{run}: a seed is missing or appears twice")
        stats = {}
        for name, (lo, hi) in bands.items():
            for stat in ("mean", "medians"):
                x = np.array([r[name][stat] for r in rows])
                stats.setdefault(name, {"band": [lo, hi]})[stat] = {
                    "average": round(float(x.mean()), 4),
                    "standard_error": round(
                        float(x.std(ddof=1) / np.sqrt(len(x))), 5),
                    "one_seed_sd": round(float(x.std(ddof=1)), 4),
                    "min": round(float(x.min()), 4),
                    "max": round(float(x.max()), 4),
                    "passes": int(((x >= lo) & (x <= hi)).sum())}
        out["runs"][run] = {
            "draws": draws, "importance_weights": weighted,
            "seeds": len(rows),
            "accepted_average": round(
                float(np.mean([r["accepted"] for r in rows])), 1),
            "shares": stats, "by_seed": rows}
    return out


def markdown(r: dict) -> str:
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    L = ["# Global shocks' share of UK variance, seed by seed", "",
         "Written by `scripts/run_global_share_seeds.py`. Share of the "
         "four-quarter-ahead forecast-error variance due to the world demand, "
         f"energy and supply shocks. Sample {r['sample']}, as in "
         "`tests/test_validation.py`. The published shares use the sample to "
         "2025Q1 and are in `results/summary.md`.", "",
         "**Posterior mean** is the share on each accepted draw, averaged. "
         "The paper's Figure 4 plots it and the tests use it. **Sum of "
         "medians** adds rescaled per-shock medians. It is reported only: "
         "the \"inside the band\" column shows what a test on it would do.",
         ""]
    for run, x in r["runs"].items():
        L += [f"## {LABELS[run]}", "",
              f"{x['seeds']} seeds, {x['accepted_average']:.0f} accepted "
              "draws on average.", "",
              "| Share | Statistic | Average | Standard error | One seed's "
              "noise | Lowest and highest | Band | Seeds inside the band |",
              "|---|---|---|---|---|---|---|---|"]
        for name, s in x["shares"].items():
            lo, hi = s["band"]
            for stat, label in (("mean", "Posterior mean"),
                                ("medians", "Sum of medians")):
                v = s[stat]
                L.append(
                    f"| {NAMES[name]} | {label} | {pct(v['average'])} | "
                    f"{100 * v['standard_error']:.2f} | "
                    f"{100 * v['one_seed_sd']:.2f} | {pct(v['min'])} to "
                    f"{pct(v['max'])} | {100 * lo:.0f} to {100 * hi:.0f}% | "
                    f"{v['passes']} of {x['seeds']} |")
        L.append("")
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs=2, type=int, metavar=("FIRST", "COUNT"))
    p.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    p.add_argument("--out", default="part.json")
    p.add_argument("--assemble", nargs="+", metavar="PART")
    a = p.parse_args()
    if a.assemble:
        r = summarise([json.load(open(f)) for f in a.assemble])
        with open(OUT + ".json", "w") as f:
            json.dump(r, f, indent=1)
            f.write("\n")
        with open(OUT + ".md", "w") as f:
            f.write(markdown(r))
        print(markdown(r))
        return
    if not a.seeds:
        p.error("give --seeds or --assemble")
    logging.disable(logging.WARNING)
    first, count = a.seeds
    part = {"code_version": code_version(), "runs": {
        run: [one(s, *RUNS[run][:2]) for s in range(first, first + count)]
        for run in a.runs}}
    with open(a.out, "w") as f:
        json.dump(part, f)


if __name__ == "__main__":
    main()
