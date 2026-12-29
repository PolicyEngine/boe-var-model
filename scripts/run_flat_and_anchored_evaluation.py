"""Do flat sterling and oil and the 2% inflation anchor work better together?

    uv run python scripts/run_flat_and_anchored_evaluation.py [--procs 4]

The plan and the rule were fixed first, in docs/flat_and_anchored.md. Origins,
seeds, draws and paths are those of run_long_run_anchor_evaluation.py. Writes
results/flat_and_anchored.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import run_external_comparison as ext  # noqa: E402
from run_coverage_evaluation import quantile_crps  # noqa: E402
from run_long_run_anchor_evaluation import (  # noqa: E402
    COLUMNS,
    CPI,
    FIRST_ORIGIN,
    GDP,
    H,
    HX,
    LAGS,
    N_DRAWS,
    N_PATHS,
    PATH_DRAWS,
    PATH_H,
    PATH_SEED,
    RATE,
    SEED,
    TAUS,
    cells,
    check_baseline,
    covid_dummies,
    dm_grid,
    drift_quantiles,
    ratios,
    rmse,
    simulate,
    weighted_quantiles,
)

from boe_var import analysis  # noqa: E402
from boe_var.bvar import BVAR, PosteriorDraw  # noqa: E402
from boe_var.conditional import FLAT_VARIABLES, flat_path_shift  # noqa: E402
from boe_var.data import load_data  # noqa: E402
from boe_var.evaluation import _drift_forecast, evaluation_code_version  # noqa: E402
from boe_var.forecast import log_to_simple_pct, unconditional_forecast  # noqa: E402
from boe_var.long_run_anchor import anchor_weights, check_target_known  # noqa: E402

FLAT = [COLUMNS.index(v) for v in FLAT_VARIABLES]
# name: (flat sterling and oil, 2% anchor)
SPECS = {"published": (False, False), "flat": (True, False),
         "anchor": (False, True), "both": (True, True)}
HEADLINE = [CPI, GDP, RATE]
LOSS_LIMIT = 1.02


def one_origin(i: int) -> dict:
    df = load_data()
    y, D = df.to_numpy(dtype=float), covid_dummies(df.index)
    o, k = FIRST_ORIGIN + i, y.shape[1]
    check_target_known(df.index[o])
    train, actual = y[: o + 1], y[o + 1: o + 1 + H]
    model = BVAR(train, lags=LAGS, dummies=D[: o + 1])
    mean = PosteriorDraw(Pi=model.B_post.T.copy(),
                         Sigma=model.S_post / max(model.df_post - k - 1, 1),
                         lags=LAGS, k=k)
    point = unconditional_forecast(mean, train, horizons=HX)
    point_shift = flat_path_shift(mean, train, FLAT, HX)
    paths = simulate(model, train, i)
    # The same draws, in the same order, as simulate() used.
    draws = model.sample_posterior(N_DRAWS, seed=SEED + len(train) - 1)
    moved = paths + np.repeat(
        [flat_path_shift(d, train, FLAT, HX) for d in draws], N_PATHS, axis=0)
    out = {"origin": str(df.index[o]), "err": {}, "crps": {}, "in68": {}, "in90": {}}
    for name, (flat, anchor) in SPECS.items():
        p = moved if flat else paths
        w = anchor_weights(p, train) if anchor else np.full(len(p), 1.0 / len(p))
        f = point + (point_shift if flat else 0.0)
        if anchor:
            f = f + np.tensordot(w, p, axes=1) - p.mean(axis=0)
        Q = weighted_quantiles(p[:, :H], w)
        at = {t: Q[..., TAUS.index(t)] for t in (0.05, 0.16, 0.84, 0.95)}
        out["err"][name] = f[:H] - actual
        out["crps"][name] = quantile_crps(Q, actual)
        out["in68"][name] = (at[0.16] <= actual) & (actual <= at[0.84])
        out["in90"][name] = (at[0.05] <= actual) & (actual <= at[0.95])
    out["err"]["drift"] = _drift_forecast(train, H) - actual
    out["crps"]["drift"] = quantile_crps(drift_quantiles(train)[:H], actual)
    return out


def geo(x) -> float:
    return round(float(np.exp(np.log(x).mean())), 4)


def rule(err, crps, origins) -> dict:
    """The four conditions of docs/flat_and_anchored.md."""
    o = np.array(origins)
    periods = {"origins_to_2019Q4": o <= "2019Q4", "origins_from_2020Q1": o > "2019Q4"}
    better = {n: geo(ratios(err, crps, "both", "published", m)[1][:, HEADLINE])
              for n, m in periods.items()}
    out = {"crps_ratio_by_period": better,
           "1_better_in_both_periods": all(v < 1 for v in better.values())}
    for label, m in (("all_origins", np.ones(len(o), bool)),
                     ("without_2020Q2_origin", o != "2020Q2")):
        r, c = ratios(err, crps, "both", "published", m)
        named = {f"{s}_{COLUMNS[j]}_h{h + 1}": float(x[h, j])
                 for s, x in (("rmse", r), ("crps", c))
                 for j in HEADLINE for h in range(H)}
        worst = max(named, key=named.get)
        mean = {n: geo(ratios(err, crps, n, "published", m)[1][:, HEADLINE])
                for n in ("flat", "anchor", "both")}
        out[label] = {
            "worst_cell": worst, "worst_ratio": round(named[worst], 4),
            "2_no_material_loss": named[worst] <= LOSS_LIMIT,
            "headline_crps_ratio": mean,
            "3_better_than_either_part": mean["both"] < min(mean["flat"], mean["anchor"])}
    out["met"] = bool(out["1_better_in_both_periods"] and all(
        out[x]["2_no_material_loss"] and out[x]["3_better_than_either_part"]
        for x in ("all_origins", "without_2020Q2_origin")))
    return out


def current_path() -> dict:
    """Today's forecast under each option, on the published recipe's paths."""
    import pandas as pd

    df = load_data()
    y = df.to_numpy(dtype=float)
    check_target_known(df.index[-1])
    rng = np.random.default_rng(PATH_SEED)
    pairs, w = ext.fit(df.loc[df.index <= pd.Period("2025Q3", "Q")], PATH_DRAWS,
                       LAGS, PATH_SEED, rng)
    _, _, yoy, pw = ext.yoy_forecast(pairs, w, y, PATH_H, N_PATHS, rng)
    level = np.empty_like(yoy)
    for h in range(PATH_H):
        level[:, h] = yoy[:, h] + (y[h - 4] if h < 4 else level[:, h - 4])
    moved = level + np.repeat([flat_path_shift(d, y, FLAT, PATH_H) for d, _ in pairs],
                              N_PATHS, axis=0)
    quarters = pd.period_range(df.index[-1] + 1, periods=PATH_H, freq="Q")
    out = {"origin": str(df.index[-1]), "seed": PATH_SEED, "draws": PATH_DRAWS,
           "accepted_draws": len(pairs), "unit": "CPI and GDP: median "
           "four-quarter rate, per cent; Bank Rate: median level, per cent"}
    for name, (flat, anchor) in SPECS.items():
        p = moved if flat else level
        v = anchor_weights(p, y, base_weights=pw) if anchor else pw
        full = np.concatenate([np.broadcast_to(y[-4:], (len(p), 4, y.shape[1])), p], 1)
        a = analysis.aggregate(full[:, 4:] - full[:, :-4], weights=v)
        b = analysis.aggregate(p, weights=v)
        pct = lambda x: round(float(log_to_simple_pct(x)), 2)  # noqa: E731
        out[name] = {str(q): {
            "cpi": pct(a["median"][h, CPI]),
            "cpi_68": [pct(a[e][h, CPI]) for e in ("lo68", "hi68")],
            "gdp": pct(a["median"][h, GDP]),
            "bank_rate": round(float(b["median"][h, RATE]), 2),
        } for h, q in enumerate(quarters)}
    return out


def build(rows, path) -> dict:
    origins = [r["origin"] for r in rows]
    get = lambda key: {n: np.array([r[key][n] for r in rows])  # noqa: E731
                       for n in rows[0][key]}
    err, crps, in68, in90 = map(get, ("err", "crps", "in68", "in90"))
    check_baseline(err, in68, in90)
    specs = {}
    for name in SPECS:
        r, c = ratios(err, crps, name, "drift")
        q = dm_grid(err[name], err["drift"])[1]
        s = {"vs_drift": {
            "rmse_ratio": cells(r), "crps_ratio": cells(c), "fdr_q_rmse": cells(q),
            "mean_rmse_ratio": geo(r), "rmse_below_of_64": int((r < 1).sum()),
            "significantly_below_of_64": int(((r < 1) & (q < 0.05)).sum())},
            "rmse": cells(rmse(err[name])),
            "coverage": {lv: {"pooled": round(float(x[name].mean()), 4),
                              **{v: round(float(x[name][:, :, j].mean()), 4)
                                 for j, v in enumerate(COLUMNS)}}
                         for lv, x in (("68", in68), ("90", in90))}}
        if name != "published":
            r, c = ratios(err, crps, name, "published")
            qr = dm_grid(err[name], err["published"])[1]
            # The test squares its inputs, so the root of CRPS tests CRPS.
            qc = dm_grid(np.sqrt(crps[name]), np.sqrt(crps["published"]))[1]
            s["vs_published"] = {
                "rmse_ratio": cells(r), "crps_ratio": cells(c),
                "fdr_q_rmse": cells(qr), "fdr_q_crps": cells(qc),
                "significantly_better_crps_of_64": int(((c < 1) & (qc < 0.05)).sum()),
                "significantly_worse_crps_of_64": int(((c > 1) & (qc < 0.05)).sum())}
        specs[name] = s
    return {
        "question": "Is the forecast better with flat sterling and oil paths and "
                    "the 2% UK CPI anchor together?",
        "plan": "docs/flat_and_anchored.md, committed before the first run",
        "rule": rule(err, crps, origins),
        "note": "Lists run over horizons 1 to 8. Ratios below 1 favour the first "
                "forecast. The drift CRPS uses the normal distribution defined in "
                "docs/long_run_anchor.md.",
        "sample_end": str(load_data().index[-1]), "origins": len(origins),
        "first_origin": origins[0], "last_origin": origins[-1],
        "seed": SEED, "draws": N_DRAWS, "paths_per_draw": N_PATHS,
        "specs": specs, "current_forecast": path,
        "limitations": [
            "Revised data, not real time.",
            "Each part had already been scored on these origins, so a pass was likely.",
            "51 overlapping origins hold few independent episodes.",
        ],
        "code_version": evaluation_code_version(extra_paths=(
            os.path.abspath(__file__),
            os.path.join(ROOT, "src", "boe_var", "conditional.py"),
            os.path.join(ROOT, "src", "boe_var", "long_run_anchor.py"),
            os.path.join(HERE, "run_long_run_anchor_evaluation.py"),
            os.path.join(HERE, "run_coverage_evaluation.py"))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--output",
                   default=os.path.join(ROOT, "results", "flat_and_anchored.json"))
    args = p.parse_args()
    n = len(load_data()) - H - FIRST_ORIGIN
    with Pool(args.procs) as pool:
        path = pool.apply_async(current_path)
        rows = pool.map(one_origin, range(n), chunksize=1)
        report = build(rows, path.get())
    with open(args.output, "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    print(json.dumps(report["rule"], indent=1))


if __name__ == "__main__":
    main()
