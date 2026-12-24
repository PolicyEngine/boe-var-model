"""How far the structural results depend on the prior (issues #11 and #45).

    uv run python scripts/run_prior_sensitivity.py --cell 0.2 1 --out-dir cells
    uv run python scripts/run_prior_sensitivity.py --assemble cells

The first form runs one cell of the grid (about 3 minutes) and writes
cells/lam0.2_mu1.json. The second reads all twelve and writes
results/prior_sensitivity.json and results/prior_sensitivity.md.

Each cell is the published replication (scripts/run_replication.py --draws
10000: 1992Q1-2025Q1, four lags, six Covid dummies, theta 1, seed 20260812)
with the Minnesota tightness lam and the sum-of-coefficients tightness mu
changed and nothing else. Smaller values are tighter. The published model
keeps lam 0.2 and mu 1. The grid shows which statements survive other
choices; it is not a search for the prior that matches the paper best.

Tags. A statement "holds across the grid" when it is true in all twelve
cells, and otherwise it "depends on the prior". The statements describe the
published run and were written before this grid was run, though issue #45 had
already reported world supply responses for some of its cells.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import run_irf_reference as ref  # noqa: E402

from boe_var import analysis  # noqa: E402
from boe_var.bvar import BVAR  # noqa: E402
from boe_var.data import load_data  # noqa: E402
from boe_var.evaluation import evaluation_code_version  # noqa: E402
from boe_var.identification import (  # noqa: E402
    SHOCKS,
    SIGN_RESTRICTIONS,
    VARIABLES,
    ess,
    identify,
)

LAMBDAS = (0.2, 0.5, 1.04)
MUS = (0.3, 0.5, 1.0, 5.0)
BASE = (0.2, 1.0)
REPORT_HORIZONS = (0, 4, 8, 20)
FEVD_QUARTERS = (4, 8, 20)
RESPONSES = ("uk_gdp", "cpisa", "bank_rate")
GROUPS = {"global": analysis.WORLD_SHOCKS, "domestic": analysis.UK_SHOCKS,
          "unidentified": [3, 7]}
STATS = ("median", "lo68", "hi68", "lo90", "hi90")
OUT_JSON = os.path.join(ROOT, "results", "prior_sensitivity.json")
OUT_MD = os.path.join(ROOT, "results", "prior_sensitivity.md")
CHECK_TOL = 1e-4
HOLDS, DEPENDS = "holds across the grid", "depends on the prior"


def key(lam: float, mu: float) -> str:
    return f"lam{lam:g}_mu{mu:g}"


KEYS = [key(lam, mu) for lam in LAMBDAS for mu in MUS]
BASE_KEY = key(*BASE)


def code_version() -> str:
    src = os.path.join(ROOT, "src", "boe_var")
    return evaluation_code_version(extra_paths=(
        os.path.join(src, "analysis.py"),
        os.path.join(src, "identification.py"),
        os.path.join(HERE, "run_irf_reference.py"),
        os.path.abspath(__file__),
    ))


def run_cell(lam: float, mu: float, n_draws: int = ref.DRAWS,
             seed: int = ref.SEED) -> dict:
    import pandas as pd

    df = load_data()
    df = df.loc[(df.index >= pd.Period(ref.EST_START, "Q"))
                & (df.index <= pd.Period(ref.EST_END, "Q"))]
    model = BVAR(df.to_numpy(float), lags=ref.LAGS,
                 dummies=ref.covid_dummies(df.index), lam=lam, mu=mu,
                 theta=ref.HYPER["theta"])
    accepted = identify(model.sample_posterior(n_draws, seed=seed),
                        rng=np.random.default_rng(seed + 1),
                        target_accepted=n_draws)
    pairs = [(d, B) for d, B, _ in accepted]
    w = np.array([t[2] for t in accepted], dtype=float)
    w /= w.sum()
    bands = analysis.irf_bands(pairs, ref.HORIZONS, weights=w)
    irf = {}
    for shock in ref.IDENTIFIED:
        j = SHOCKS.index(shock)
        irf[shock] = {
            var: {f"h{h}": {s: round(float(bands[s][i, j, h])
                                     * ref.UNIT_SCALE[var], 6)
                            for s in STATS}
                  for h in REPORT_HORIZONS}
            for i, var in enumerate(VARIABLES)}
    fevd = {}
    singles = {s: [SHOCKS.index(s)] for s in ref.IDENTIFIED}
    for q in FEVD_QUARTERS:
        g = analysis.fevd_group_shares(pairs, GROUPS | singles, q, weights=w)
        fevd[f"q{q}"] = {
            var: {name: {s: round(float(b[s][VARIABLES.index(var)]), 6)
                         for s in ("mean", *STATS)}
                  for name, b in g.items()}
            for var in ("uk_gdp", "cpisa")}
    return {"lam": lam, "mu": mu, "draws": n_draws, "seed": seed,
            "accepted": len(pairs), "ess": round(float(ess(w)), 1),
            "log_marginal_likelihood":
                round(model.log_marginal_likelihood(), 2),
            "code_version": code_version(), "irf": irf, "fevd": fevd}


# --------------------------------------------------------------------------
# Statements, each a function of one cell
# --------------------------------------------------------------------------

def _m(c, shock, var, h, stat="median"):
    return c["irf"][shock][var][f"h{h}"][stat]


def _f(c, var, name, q=4):
    return c["fevd"][f"q{q}"][var][name]["mean"]


STATEMENTS = [
    ("A monetary-policy tightening leaves UK GDP lower at quarters 4, 8 and "
     "20 (median)",
     lambda c: all(_m(c, "uk_monpol", "uk_gdp", h) < 0 for h in (4, 8, 20))),
    ("The 68% set for that UK GDP response excludes zero at quarter 8",
     lambda c: _m(c, "uk_monpol", "uk_gdp", 8, "hi68") < 0),
    ("A monetary-policy tightening leaves UK CPI lower at quarters 4, 8 and "
     "20 (median)",
     lambda c: all(_m(c, "uk_monpol", "cpisa", h) < 0 for h in (4, 8, 20))),
    ("The 68% set for that UK CPI response excludes zero at quarter 20",
     lambda c: _m(c, "uk_monpol", "cpisa", 20, "hi68") < 0),
    ("Bank Rate is still more than half its impact rise 20 quarters after a "
     "monetary-policy tightening (ratio of medians)",
     lambda c: _m(c, "uk_monpol", "bank_rate", 20)
     > 0.5 * _m(c, "uk_monpol", "bank_rate", 0)),
    ("UK GDP is higher 4 quarters after a positive world supply shock "
     "(median)",
     lambda c: _m(c, "world_supply", "uk_gdp", 4) > 0),
    ("UK GDP is lower 20 quarters after a positive world supply shock "
     "(median)",
     lambda c: _m(c, "world_supply", "uk_gdp", 20) < 0),
    ("The 68% set for UK GDP 20 quarters after a world supply shock "
     "contains zero",
     lambda c: _m(c, "world_supply", "uk_gdp", 20, "lo68") < 0
     < _m(c, "world_supply", "uk_gdp", 20, "hi68")),
    ("Global shocks' share of UK GDP variance after four quarters is within "
     "5 points of the paper's 40%",
     lambda c: abs(_f(c, "uk_gdp", "global") - 0.40) <= 0.05),
    ("Global shocks' share of UK CPI variance after four quarters is within "
     "5 points of the paper's 50%",
     lambda c: abs(_f(c, "cpisa", "global") - 0.50) <= 0.05),
    ("Global shocks explain more of UK CPI variance than domestic shocks "
     "after four quarters",
     lambda c: _f(c, "cpisa", "global") > _f(c, "cpisa", "domestic")),
    ("Monetary policy is not the largest identified domestic source of UK "
     "GDP variance after four quarters",
     lambda c: _f(c, "uk_gdp", "uk_monpol")
     < max(_f(c, "uk_gdp", "uk_demand"), _f(c, "uk_gdp", "uk_supply"))),
]


def tag_statements(cells: dict) -> list[dict]:
    out = []
    for text, test in STATEMENTS:
        true = [k for k in KEYS if test(cells[k])]
        out.append({"statement": text,
                    "true_in_published_cell": BASE_KEY in true,
                    "cells_true": len(true),
                    "false_in": [k for k in KEYS if k not in true],
                    "tag": HOLDS if len(true) == len(KEYS) else DEPENDS})
    return out


def tag_signs(cells: dict) -> list[dict]:
    """Does the sign of each median response match the published cell's?"""
    out = []
    for shock in ref.IDENTIFIED:
        restricted = {VARIABLES[i] for i, _ in SIGN_RESTRICTIONS[shock]}
        for var in RESPONSES:
            for h in REPORT_HORIZONS:
                v = {k: _m(cells[k], shock, var, h) for k in KEYS}
                base = np.sign(v[BASE_KEY])
                agree = sum(np.sign(x) == base for x in v.values())
                out.append({
                    "shock": shock, "variable": var, "h": h,
                    "published": v[BASE_KEY],
                    "min": min(v.values()), "max": max(v.values()),
                    "cells_same_sign": int(agree),
                    "imposed": h == 0 and var in restricted,
                    "tag": HOLDS if agree == len(KEYS) else DEPENDS})
    return out


def difference_from_reference(cell: dict) -> float:
    """Largest gap to results/irf_reference.json (inf if draws differ)."""
    with open(ref.OUT_JSON) as f:
        committed = json.load(f)
    if (cell["accepted"], cell["ess"]) != (committed["accepted"],
                                           committed["ess"]):
        return float("inf")
    return max(abs(cell["irf"][s][v][f"h{h}"][stat]
                   - committed["irf"][s][v][stat][h])
               for s in ref.IDENTIFIED for v in VARIABLES
               for h in REPORT_HORIZONS for stat in STATS)


def assemble(cells: dict) -> dict:
    if sorted(cells) != sorted(KEYS):
        raise SystemExit(f"cells missing: {sorted(set(KEYS) - set(cells))}")
    current = code_version()
    for k, c in cells.items():
        if (c["draws"], c["seed"]) != (ref.DRAWS, ref.SEED):
            raise SystemExit(f"{k}: wrong draws or seed")
        if c["code_version"] != current:
            raise SystemExit(f"{k}: made by different code or data")
    gap = difference_from_reference(cells[BASE_KEY])
    if gap > CHECK_TOL:
        raise SystemExit("the published cell does not reproduce "
                         f"results/irf_reference.json (difference {gap:.3g})")
    return {
        "method": "the published replication re-run with the Minnesota "
                  "tightness lam and the sum-of-coefficients tightness mu "
                  "changed and nothing else; importance-weighted responses "
                  "to one-standard-deviation shocks, on levels (percent; "
                  "basis points for bank_rate), and shares of forecast-error "
                  "variance",
        "note": "Report only. The published model keeps lam 0.2 and mu 1.",
        "lambdas": list(LAMBDAS), "mus": list(MUS), "published": BASE_KEY,
        "draws": ref.DRAWS, "seed": ref.SEED, "lags": ref.LAGS,
        "theta": ref.HYPER["theta"],
        "sample": {"start": ref.EST_START, "end": ref.EST_END},
        "code_version": current,
        "statements": tag_statements(cells),
        "response_signs": tag_signs(cells),
        "cells": {k: {n: v for n, v in cells[k].items()
                      if n not in ("draws", "seed", "code_version")}
                  for k in KEYS},
    }


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

def _grid(cells, value) -> list[str]:
    lines = ["| λ | " + " | ".join(f"μ = {m:g}" for m in MUS) + " |",
             "|---|" + "---|" * len(MUS)]
    for lam in LAMBDAS:
        row = []
        for m in MUS:
            t = value(cells[key(lam, m)])
            row.append(f"**{t}**" if (lam, m) == BASE else t)
        lines.append(f"| {lam:g} | " + " | ".join(row) + " |")
    return lines + [""]


def markdown(r: dict) -> str:
    cells = r["cells"]
    base = cells[BASE_KEY]
    signs = r["response_signs"]
    free = [s for s in signs if not s["imposed"]]
    dep = [s for s in free if s["tag"] == DEPENDS]

    def path(shock, var, digits):
        return lambda c: " / ".join(
            f"{_m(c, shock, var, h):.{digits}f}" for h in REPORT_HORIZONS)

    def share(var, q=4):
        return lambda c: " / ".join(
            f"{100 * _f(c, var, g, q):.0f}" for g in GROUPS)

    L = [
        "# Prior sensitivity of the structural results", "",
        "Generated by `scripts/run_prior_sensitivity.py`; do not edit by "
        "hand. Issues #11 and #45.", "",
        f"The published replication ({r['draws']:,} posterior draws, seed "
        f"{r['seed']}, {r['sample']['start']}–{r['sample']['end']}, "
        f"{r['lags']} lags) re-run at three values of the Minnesota "
        "tightness λ and four of the sum-of-coefficients tightness μ. "
        "Smaller is tighter. Nothing else changes. The published cell "
        f"(λ 0.2, μ 1) is in bold: {base['accepted']} accepted draws, ESS "
        f"{base['ess']}.", "",
        "The published prior is not changed by this. The grid is not a "
        "search for the prior closest to the paper.", "",
        "## Which statements depend on the prior", "",
        "A statement holds across the grid when it is true in all "
        f"{len(KEYS)} cells. Medians near zero can change sign through "
        "simulation noise alone.", "",
        "| Statement | True in | Tag |", "|---|---|---|"]
    for s in r["statements"]:
        L.append(f"| {s['statement']} | {s['cells_true']} of {len(KEYS)} | "
                 f"{s['tag']} |")
    L += ["", "## Signs of the median responses", "",
          f"UK GDP, UK CPI and Bank Rate after each of the six shocks, at "
          f"quarters 0, 4, 8 and 20. Leaving out the "
          f"{len(signs) - len(free)} signs that are imposed, {len(free)} "
          f"remain. {len(free) - len(dep)} keep the published sign in every "
          f"cell. {len(dep)} do not:", ""]
    if dep:
        L += ["| Shock | Variable | Quarter | Published | Range over the "
              "grid | Same sign in |", "|---|---|---|---|---|---|"]
        for s in dep:
            d = 1 if s["variable"] == "bank_rate" else 2
            L.append(
                f"| {ref.LABELS[s['shock']]} | {ref.LABELS[s['variable']]} | "
                f"{s['h']} | {s['published']:.{d}f} | {s['min']:.{d}f} to "
                f"{s['max']:.{d}f} | {s['cells_same_sign']} of "
                f"{len(KEYS)} |")
        L.append("")
    L += ["## Median responses at quarters 0 / 4 / 8 / 20", "",
          "One-standard-deviation shocks, levels, percent (Bank Rate in "
          "basis points).", ""]
    for shock in ref.IDENTIFIED:
        for var in RESPONSES:
            L += [f"### {ref.LABELS[shock]} → {ref.LABELS[var]}", ""]
            L += _grid(cells, path(shock, var, 1 if var == "bank_rate"
                                   else 2))
    L += ["## Variance shares", "",
          "Posterior mean share, percent: global / domestic / unidentified.",
          ""]
    for q in FEVD_QUARTERS:
        for var, name in (("uk_gdp", "UK GDP"), ("cpisa", "UK CPI")):
            L += [f"### {name}, {q} quarters ahead", ""]
            L += _grid(cells, share(var, q))
    L += ["## Sampler and fit", "", "Accepted draws / effective sample size.",
          ""]
    L += _grid(cells, lambda c: f"{c['accepted']} / {c['ess']:.0f}")
    L += ["Log marginal likelihood.", ""]
    L += _grid(cells, lambda c: f"{c['log_marginal_likelihood']:.1f}")
    return "\n".join(L).rstrip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cell", nargs=2, type=float, metavar=("LAM", "MU"))
    ap.add_argument("--draws", type=int, default=ref.DRAWS)
    ap.add_argument("--out-dir", default="cells")
    ap.add_argument("--assemble", metavar="DIR",
                    help="directory holding the twelve cell files")
    args = ap.parse_args()
    if args.cell:
        os.makedirs(args.out_dir, exist_ok=True)
        c = run_cell(*args.cell, n_draws=args.draws)
        with open(os.path.join(args.out_dir, key(*args.cell) + ".json"),
                  "w") as f:
            json.dump(c, f, indent=1)
        print(key(*args.cell), c["accepted"], c["ess"],
              _m(c, "world_supply", "uk_gdp", 20))
    if args.assemble:
        cells = {}
        for k in KEYS:
            with open(os.path.join(args.assemble, k + ".json")) as f:
                cells[k] = json.load(f)
        report = assemble(cells)
        with open(OUT_JSON, "w") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
        with open(OUT_MD, "w", encoding="utf-8") as f:
            f.write(markdown(report))
        print("wrote results/prior_sensitivity.json and .md")


if __name__ == "__main__":
    main()
