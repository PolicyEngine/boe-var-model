"""How much the headline results move between two data vintages, against noise.

    uv run python scripts/compare_data_vintages.py --seeds 0 16 --out part.json
    uv run python scripts/compare_data_vintages.py --assemble PART [PART ...]

One published run uses one seed, so a before-and-after pair mixes the effect
of the data with simulation noise. This script runs the published recipes on
both datasets for many seeds, the same seeds on each, and reports

* the mean on each dataset over the seeds;
* the change in the mean, with its standard error (the standard deviation of
  the seed-by-seed change over the square root of the number of seeds);
* the noise of one run: the standard deviation across seeds.

Recipes: the replication (10,000 draws, scripts/run_prior_sensitivity.py cell
lam 0.2, mu 1), the comparison with the paper (scripts/run_irf_reference.py),
the forecast (6,000 draws, five paths, scripts/run_external_comparison.py) and,
for the first --coverage-seeds seeds of each part, band coverage
(scripts/run_coverage_evaluation.py). Reads committed files only and changes
none of them; --assemble writes results/data_vintage_comparison.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import build_evaluation as ev  # noqa: E402
import run_coverage_evaluation as cov  # noqa: E402
import run_external_comparison as ext  # noqa: E402
import run_irf_reference as ref  # noqa: E402
import run_prior_sensitivity as grid  # noqa: E402

from boe_var import forecast  # noqa: E402
from boe_var import unemployment_satellite as satellite  # noqa: E402
from boe_var.data import load_data  # noqa: E402
from boe_var.identification import ess  # noqa: E402

FILES = {"old": "data/vintages/2026-11-17/boe_var_data.csv",
         "new": "data/vintages/2026-12-24/boe_var_data.csv"}
# This is a record of the 24 December 2026 change, on the sample end then used.
EST_END = "2025Q1"
FORECAST_DRAWS, FORECAST_PATHS, FORECAST_HORIZONS = 6000, 5, 14
QUARTERS = ("2026Q3", "2026Q4", "2027Q3", "2027Q4", "2028Q3", "2028Q4",
            "2029Q3", "2029Q4")
COVID = pd.period_range("2020Q1", "2021Q2", freq="Q")
OUT = os.path.join(ROOT, "results", "data_vintage_comparison")
NAMES = {"uk_gdp": "UK GDP", "cpisa": "UK CPI", "bank_rate": "Bank Rate"}
SHOCKS = {"uk_monpol": "UK monetary policy", "world_demand": "World demand",
          "world_supply": "World supply", "world_energy": "World energy",
          "uk_demand": "UK demand", "uk_supply": "UK supply"}
SECTIONS = ("Sampler", "Variance shares at one year (%)",
            "Median responses (%, Bank Rate in bp)", "Against the paper",
            "Forecast (CPI and GDP year on year; Bank Rate and unemployment, %)",
            "Band coverage (%)")


def structural(df: pd.DataFrame, seed: int) -> dict:
    grid.load_data = ref.load_data = lambda: df
    c = grid.run_cell(*grid.BASE, seed=seed)
    out = {(0, "Accepted draws of 10,000"): c["accepted"],
           (0, "Effective sample size"): c["ess"]}
    for var in ("uk_gdp", "cpisa"):
        for g in grid.GROUPS:
            out[1, f"{NAMES[var]}: {g}"] = 100 * c["fevd"]["q4"][var][g]["mean"]
        for shock in ref.IDENTIFIED:
            out[1, f"{NAMES[var]}: {SHOCKS[shock]}"] = (
                100 * c["fevd"]["q4"][var][shock]["mean"])
    for shock in ref.IDENTIFIED:
        for var in ("uk_gdp", "cpisa", "bank_rate"):
            for h in (0, 4, 8, 20):
                out[2, f"{SHOCKS[shock]} to {NAMES[var]}, h={h}"] = (
                    c["irf"][shock][var][f"h{h}"]["median"])
    cmp_ = ref.compare(ref.reference_irfs(seed=seed)["irf"], ref.load_paper())
    out[3, "Paper median inside the 68% set (%)"] = 100 * cmp_["share_inside_68"]
    out[3, "Paper median inside the 90% set (%)"] = 100 * cmp_["share_inside_90"]
    out[3, "Panels inside 90% throughout, of 48"] = cmp_["panels_fully_inside_90"]
    return out


def forecasts(df: pd.DataFrame, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    est = df.loc[df.index <= pd.Period(EST_END, "Q")]
    pairs, w = ext.fit(est, FORECAST_DRAWS, ref.LAGS, seed, rng)
    agg, levels, _, _ = ext.yoy_forecast(pairs, w, df.to_numpy(float),
                                         FORECAST_HORIZONS, FORECAST_PATHS, rng)
    out = {(4, "Effective sample size, forecast run"): float(ess(w))}
    y = df.to_numpy(float)
    okun = satellite.fit_default([str(q) for q in df.index[4:]],
                                 forecast.yoy(y)[:, ext.I_GDP],
                                 end=EST_END)
    _, u = satellite.load_unemployment()
    unemployment = okun.forecast(agg["median"][:, ext.I_GDP], u[-1],
                                 u[-1] - u[-2])
    for q in QUARTERS:
        h = (pd.Period(q, "Q") - df.index[-1]).n - 1
        for name, i in (("CPI", ext.I_CPI), ("GDP", ext.I_GDP)):
            out[4, f"{name} {q}, median"] = float(
                ext.SIMPLE(agg["median"][h, i]))
        out[4, f"Bank Rate {q}, median"] = float(
            levels["median"][h, ext.I_BANK_RATE])
        out[4, f"Unemployment {q}, median"] = float(unemployment[h])
        for name, i in (("CPI", ext.I_CPI), ("GDP", ext.I_GDP)):
            for k, label in (("lo68", "low"), ("hi68", "high")):
                out[4, f"{name} {q}, 68% {label}"] = float(
                    ext.SIMPLE(agg[k][h, i]))
    return out


def coverage(df: pd.DataFrame, seed: int) -> dict:
    dummies = np.column_stack([(df.index == q).astype(float) for q in COVID])
    record: dict = {}
    cov.run_coverage(df.to_numpy(float), dummies=dummies, seed=seed,
                     record=record)
    inside = ev.inside_arrays(
        {"stretch": {str(k): v for k, v in record["stretch"].items()}})
    labels = {"raw68": "68% bands, unscaled", "raw90": "90% bands, unscaled",
              "split90": "90% bands, scaled on earlier origins"}
    return {(5, labels[k]): 100 * float(np.nanmean(v))
            for k, v in inside.items()}


def run(first: int, count: int, n_coverage: int) -> dict:
    data = {k: load_data(os.path.join(ROOT, f)) for k, f in FILES.items()}
    rows = []
    for n, s in enumerate(range(first, first + count)):
        row = {"seed": s}
        for k, df in data.items():
            values = structural(df, s) | forecasts(df, s)
            if n < n_coverage:
                values |= coverage(df, s)
            row[k] = {f"{i}|{name}": v for (i, name), v in values.items()}
        rows.append(row)
        print("seed", s, "done", flush=True)
    return {"rows": rows}


def assemble(parts: list[str]) -> dict:
    rows = []
    for p in parts:
        with open(p) as f:
            rows += json.load(f)["rows"]
    seeds = sorted(r["seed"] for r in rows)
    if len(set(seeds)) != len(seeds):
        raise SystemExit("a seed appears twice")
    out = []
    for key in max((r["old"] for r in rows), key=len):
        have = [r for r in rows if key in r["old"]]
        a, b = (np.array([r[k][key] for r in have]) for k in ("old", "new"))
        d, n = b - a, len(have)
        i, name = key.split("|", 1)
        se = float(d.std(ddof=1) / np.sqrt(n))
        out.append({"section": SECTIONS[int(i)], "name": name, "seeds": n,
                    "old": round(float(a.mean()), 5),
                    "new": round(float(b.mean()), 5),
                    "change": round(float(d.mean()), 5), "se": round(se, 5),
                    "one_run_sd": round(float(b.std(ddof=1)), 5),
                    "clear_of_noise": bool(abs(d.mean()) > 3 * se)})
    out.sort(key=lambda r: SECTIONS.index(r["section"]))
    return {"method": __doc__.split("\n\n")[2].strip(), "files": FILES,
            "seeds": len(seeds), "rows": out}


def markdown(r: dict) -> str:
    tested = r["rows"]
    clear = [x for x in tested if x["clear_of_noise"]]
    L = ["# Two data vintages compared, with simulation noise", "",
         "Generated by `scripts/compare_data_vintages.py`; do not edit by hand.",
         "", f"Old: `{r['files']['old']}`. New: `{r['files']['new']}`. "
         "The two differ in `world_cpi` only (`data/README.md`).", "",
         f"Means over {r['seeds']} seeds, the same seeds on both datasets. "
         "The standard error is that of the change in the mean. \"One run\" is "
         "the standard deviation across seeds, the noise in any single "
         "published number. A change is marked \"yes\" when it is over three "
         "standard errors. That says the data moved the number, not that the "
         "move is large.", "",
         f"{len(clear)} of {len(tested)} numbers are clear of noise. The "
         "largest of those changes is "
         f"{max((abs(x['change']) / x['one_run_sd'] for x in clear), default=0):.2f} "
         "of one run's noise.", ""]
    for s in SECTIONS:
        rows = [x for x in r["rows"] if x["section"] == s]
        if not rows:
            continue
        note = f" ({rows[0]['seeds']} seeds)" if s.startswith("Band") else ""
        L += [f"## {s}{note}", "",
              "| | Old | New | Change | Standard error | One run | Clear of noise |",
              "|---|---|---|---|---|---|---|"]
        dp = 3 if s.startswith("Median") else 2
        L += [f"| {x['name']} | {x['old']:.{dp}f} | {x['new']:.{dp}f} | "
              f"{x['change']:+.{dp}f} | {x['se']:.{dp}f} | "
              f"{x['one_run_sd']:.{dp}f} | "
              f"{'yes' if x['clear_of_noise'] else 'no'} |" for x in rows]
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs=2, type=int, metavar=("FIRST", "COUNT"))
    ap.add_argument("--coverage-seeds", type=int, default=2)
    ap.add_argument("--out", default="part.json")
    ap.add_argument("--assemble", nargs="+", metavar="PART")
    args = ap.parse_args()
    if args.assemble:
        r = assemble(args.assemble)
        with open(OUT + ".json", "w") as f:
            json.dump(r, f, indent=1)
            f.write("\n")
        with open(OUT + ".md", "w") as f:
            f.write(markdown(r))
        print(markdown(r))
    elif args.seeds:
        with open(args.out, "w") as f:
            json.dump(run(*args.seeds, args.coverage_seeds), f)
    else:
        ap.error("give --seeds or --assemble")


if __name__ == "__main__":
    main()
