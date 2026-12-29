"""Two checks on the marks this model is scored against.

    uv run python scripts/check_paper_claims.py

1. Figure 4 of the paper: which shock is each colour? Compares the drawn shares
   (data/external/brignone_piffer_2025_fig4_fevd_shares.csv) with this model's,
   under the printed legend and under every other assignment.
2. The forecast rule: how many of the 64 tests would a forecast with no error
   at all pass?

Writes results/paper_claims.json. Neither check changes the model.
"""

from __future__ import annotations

import csv
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from boe_var import analysis
from boe_var.bvar import BVAR
from boe_var.data import COLUMNS, load_data
from boe_var.evaluation import (_diebold_mariano, benjamini_hochberg,
                                rolling_origin_evaluation)
from boe_var.identification import SHOCKS, identify

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG4 = os.path.join(ROOT, "data", "external",
                    "brignone_piffer_2025_fig4_fevd_shares.csv")
OUT = os.path.join(ROOT, "results", "paper_claims.json")
COLOURS = ["cyan", "yellow", "orange", "blue", "green", "red"]
WORLD = {"cyan": "world_demand", "yellow": "world_supply",
         "orange": "world_energy"}
LEGEND = ("uk_demand", "uk_supply", "uk_monpol")  # blue, green, red
KEEP, DRAWS, SEEDS = 21, 10_000, (20260812, 20260819, 20260826, 20260833)


def covid(index) -> np.ndarray:
    return np.column_stack([(index == q).astype(float) for q in
                            pd.period_range("2020Q1", "2021Q2", freq="Q")])


def figure() -> np.ndarray:
    """Shares by variable, colour and quarter."""
    out = np.full((len(COLUMNS), len(COLOURS), KEEP), np.nan)
    with open(FIG4) as f:
        for r in csv.DictReader(f):
            out[COLUMNS.index(r["variable"]), COLOURS.index(r["colour"]),
                int(r["horizon"])] = float(r["share"])
    return out


def model_shares() -> np.ndarray:
    """Posterior mean shares on the paper's sample, averaged over seeds."""
    df = load_data().loc[pd.Period("1992Q1", "Q"):pd.Period("2023Q2", "Q")]
    model = BVAR(df.to_numpy(float), lags=4, dummies=covid(df.index),
                 lam=0.2, mu=1.0, theta=1.0)
    runs = []
    for seed in SEEDS:
        kept = identify(model.sample_posterior(DRAWS, seed=seed),
                        rng=np.random.default_rng(seed + 1),
                        compute_weights=True)
        w = np.array([k[2] for k in kept], dtype=float)
        runs.append(sum(wi * analysis.fevd(d, B, horizons=KEEP)
                        for (d, B, _), wi in zip(kept, w / w.sum())))
    return np.mean(runs, axis=0)[:, :, :KEEP]


def figure_labels() -> dict:
    fig, ours = figure(), model_shares()
    index = {s: i for i, s in enumerate(SHOCKS)}

    def gap(shocks) -> float:
        cols = [index[s] for s in shocks]
        return float(100 * np.sqrt(np.mean((fig[:, 3:] - ours[:, cols]) ** 2)))

    rest = [s for s in SHOCKS if s not in WORLD.values()]
    ranked = sorted((gap(p), p) for p in itertools.permutations(rest, 3))
    world = [COLUMNS.index(v) for v in ("world_gdp", "world_cpi", "oil_price")]
    year = 3  # the fourth quarter, as in analysis.fevd_group_shares
    cpi = fig[COLUMNS.index("cpisa"), :, year]
    return {
        "impact_share_of_world_variables": {
            c: [round(float(v), 4) for v in fig[world, j, 0]]
            for j, c in enumerate(COLOURS)},
        "rms_gap_points": {"printed_legend": round(gap(LEGEND), 2),
                           "best": round(ranked[0][0], 2),
                           "second_best": round(ranked[1][0], 2)},
        "assignments_tried": len(ranked),
        "best_blue_green_red": list(ranked[0][1]),
        "uk_cpi_after_four_quarters": {
            "blue_green_red_as_printed": round(float(cpi[3:].sum()), 4),
            "everything_above_blue": round(float(1 - cpi[:4].sum()), 4),
            "text_of_the_paper": 0.40}}


def forecast_rule() -> dict:
    df = load_data()
    rows = rolling_origin_evaluation(
        df.to_numpy(float), lags=4, horizons=8, first_origin=80,
        dummies=covid(df.index))["horizons"]
    drift = [np.asarray(r["drift_errors_by_origin"]) for r in rows]

    def passes(errors) -> dict:
        p = np.array([_diebold_mariano(e, b, h + 1)[1]
                      for h, (e, b) in enumerate(zip(errors, drift))])
        q = benjamini_hochberg(p.ravel()).reshape(p.shape)
        better = np.array([(e ** 2).mean(0) < (b ** 2).mean(0)
                           for e, b in zip(errors, drift)])
        ok = better & (q < 0.05)
        return {"passes": int(ok.sum()),
                "passes_without_adjustment": int((better & (p < 0.05)).sum()),
                "smallest_q": round(float(np.nanmin(q)), 4),
                "by_variable": dict(zip(COLUMNS, map(int, ok.sum(0))))}

    targets = [df.index[np.arange(80, 80 + len(drift[0])) + h]
               for h in range(1, len(drift) + 1)]
    normal = [~np.isin(t, pd.period_range("2020Q1", "2021Q2", freq="Q"))
              for t in targets]

    def perfect(extra=0, lags=None, one_sided=False, keep=None) -> int:
        """Passes for a zero-error forecast under another version of the
        test: Bartlett weights, a chosen number of lags, one or two sides."""
        p = []
        for h, b in enumerate(drift):
            d = -b ** 2 if keep is None else -b[keep[h]] ** 2
            n, top, steps = len(d), h + extra if lags is None else lags, h + 1
            x = d - d.mean(0)
            var = (x * x).mean(0) + 2 * sum(
                (1 - k / (top + 1)) * (x[k:] * x[:-k]).sum(0) / n
                for k in range(1, top + 1))
            small = (n + 1 - 2 * steps + steps * (steps - 1) / n) / n
            left = stats.t.cdf(d.mean(0) / np.sqrt(var / n) * np.sqrt(small),
                               n - 1)
            p.append(left if one_sided else 2 * np.minimum(left, 1 - left))
        q = benjamini_hochberg(np.array(p).ravel())
        return int((q < 0.05).sum())

    other = {"one_sided": perfect(one_sided=True),
             "four_more_lags": perfect(extra=4),
             "four_more_lags_one_sided": perfect(extra=4, one_sided=True),
             "twelve_lags": perfect(lags=12),
             "twelve_lags_one_sided": perfect(lags=12, one_sided=True),
             "covid_targets_left_out": perfect(keep=normal)}
    return {"tests": 64, "needed": 32, "origins": len(drift[0]),
            "this_model": passes([np.asarray(r["bvar_errors_by_origin"])
                                  for r in rows]),
            "forecast_with_no_error": passes([0 * b for b in drift]),
            "no_error_under_other_versions_of_the_test": other}


def main() -> None:
    out = {"written_by": "scripts/check_paper_claims.py",
           "figure_4": figure_labels(), "forecast_rule": forecast_rule()}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
