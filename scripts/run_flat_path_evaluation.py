"""Does holding sterling and oil flat make the forecasts more accurate?

    uv run python scripts/run_flat_path_evaluation.py

Rolling origins as in run_rolling_evaluation.py (50 origins, 8 horizons, six
Covid dummies), with the prior the published forecasts use: the BVAR defaults,
as in run_forecast_revision.py and the hosted forecast. The replication of the
paper adds theta = 1; the forecasts do not. Writes
results/flat_path_evaluation.json. Every candidate tried is reported.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

from run_rolling_evaluation import covid_dummies  # noqa: E402

from boe_var.bvar import BVAR, PosteriorDraw  # noqa: E402
from boe_var.conditional import flat_path_shift  # noqa: E402
from boe_var.data import COLUMNS, load_data  # noqa: E402
from boe_var.evaluation import (  # noqa: E402
    _diebold_mariano,
    _drift_forecast,
    benjamini_hochberg,
)
from boe_var.forecast import sample_forecast, unconditional_forecast  # noqa: E402

H, FIRST, SEED, DRAWS, PATHS = 8, 80, 20261226, 200, 5
CANDIDATES = {"unconditional": (), "flat_eri": ("eri",),
              "flat_eri_oil": ("eri", "oil_price"),
              "flat_eri_oil_rate": ("eri", "oil_price", "bank_rate")}
BANDED = ("unconditional", "flat_eri_oil")


def _rmse(e, axis=1):
    return np.sqrt((e ** 2).mean(axis=axis))


def _cells(a):
    return {v: [round(float(x), 4) for x in a[:, j]] for j, v in enumerate(COLUMNS)}


def main() -> None:
    df = load_data()
    y, D = df.to_numpy(dtype=float), covid_dummies(df.index)
    k = y.shape[1]
    origins = range(FIRST, len(y) - H)
    err = {n: [] for n in CANDIDATES}
    hit = {n: {68: [], 90: []} for n in BANDED}
    drift, rw = [], []
    for o in origins:
        train, actual = y[:o + 1], y[o + 1:o + 1 + H]
        model = BVAR(train, lags=4, dummies=D[:o + 1])
        mean = PosteriorDraw(Pi=model.B_post.T.copy(),
                             Sigma=model.S_post / max(model.df_post - k - 1, 1),
                             lags=4, k=k)
        base = unconditional_forecast(mean, train, horizons=H)
        for n, names in CANDIDATES.items():
            idx = [COLUMNS.index(v) for v in names]
            err[n].append(base + flat_path_shift(mean, train, idx, H) - actual)
        drift.append(_drift_forecast(train, H) - actual)
        rw.append(train[-1] - actual)
        rng = np.random.default_rng([SEED, o])
        sims = {n: [] for n in BANDED}
        for draw in model.sample_posterior(DRAWS, seed=SEED + o):
            paths = [sample_forecast(draw, train, horizons=H, rng=rng)
                     for _ in range(PATHS)]
            for n in BANDED:
                idx = [COLUMNS.index(v) for v in CANDIDATES[n]]
                s = flat_path_shift(draw, train, idx, H)
                sims[n] += [p + s for p in paths]
        for n in BANDED:
            for level in (68, 90):
                lo, hi = np.percentile(sims[n], [50 - level / 2, 50 + level / 2], axis=0)
                hit[n][level].append((lo <= actual) & (actual <= hi))
    stack = lambda e: np.asarray(e).transpose(1, 0, 2)  # noqa: E731
    err = {n: stack(e) for n, e in err.items()}
    drift, rw = stack(drift), stack(rw)
    half = len(origins) // 2
    geo = lambda r: round(float(np.exp(np.log(r).mean())), 4)  # noqa: E731
    others = [j for j, v in enumerate(COLUMNS) if v not in ("eri", "oil_price")]
    out = {}
    for n, e in err.items():
        r = _rmse(e) / _rmse(drift)
        p = np.array([_diebold_mariano(e[h], drift[h], h + 1)[1] for h in range(H)])
        q = benjamini_hochberg(p.ravel()).reshape(p.shape)
        out[n] = {
            "held_flat": list(CANDIDATES[n]),
            "mean_relative_rmse_vs_drift": geo(r),
            "mean_first_half": geo(_rmse(e[:, :half]) / _rmse(drift[:, :half])),
            "mean_second_half": geo(_rmse(e[:, half:]) / _rmse(drift[:, half:])),
            "mean_excluding_eri_and_oil": geo(r[:, others]),
            "below_drift_of_64": int((r < 1).sum()),
            "significantly_below_drift_of_64": int(((r < 1) & (q < 0.05)).sum()),
            "relative_rmse_vs_drift": _cells(r),
            "relative_rmse_vs_random_walk": _cells(_rmse(e) / _rmse(rw)),
        }
        if n != "unconditional":
            b = err["unconditional"]
            pu = np.array([_diebold_mariano(e[h], b[h], h + 1)[1] for h in range(H)])
            qu = benjamini_hochberg(pu.ravel()).reshape(pu.shape)
            ru = _rmse(e) / _rmse(b)
            out[n]["relative_rmse_vs_unconditional"] = _cells(ru)
            out[n]["q_vs_unconditional"] = _cells(qu)
            out[n]["significantly_better_than_unconditional_of_64"] = int(((ru < 1) & (qu < 0.05)).sum())
            out[n]["significantly_worse_than_unconditional_of_64"] = int(((ru > 1) & (qu < 0.05)).sum())
        if n in hit:
            out[n]["coverage"] = {
                str(level): {"pooled": round(float(np.mean(hit[n][level])), 4),
                             **{v: round(float(np.asarray(hit[n][level])[:, :, j].mean()), 4)
                                for j, v in enumerate(COLUMNS)}}
                for level in (68, 90)}
    report = {
        "method": "geometric mean over 8 variables and 8 horizons of RMSE "
                  "relative to a random walk with drift; below 1 is better",
        "origins": len(origins), "first_origin": str(df.index[FIRST]),
        "last_origin": str(df.index[len(y) - H - 1]), "sample_end": str(df.index[-1]),
        "seed": SEED, "draws": DRAWS, "paths_per_draw": PATHS,
        "also_tried": "On the same data, before these candidates: equal-weight "
                      "averages with the random walk and with drift, and a "
                      "random walk substituted for sterling alone.",
        "limitations": [
            "Revised data, not real time.",
            "The candidates were compared on these origins, so the gain is "
            "not a clean out-of-sample result. New quarters are.",
        ],
        "candidates": out}
    with open(os.path.join(ROOT, "results", "flat_path_evaluation.json"), "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    for n, v in out.items():
        print(n, {a: b for a, b in v.items() if not isinstance(b, dict)}, v.get("coverage"))
    f = out["flat_eri_oil"]
    for key in ("relative_rmse_vs_unconditional", "q_vs_unconditional"):
        print(key)
        for v, x in f[key].items():
            print("  %-11s" % v, x)


if __name__ == "__main__":
    main()
