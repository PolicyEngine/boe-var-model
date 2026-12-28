"""Does anchoring UK CPI inflation at 2% make the forecasts more accurate?

    uv run python scripts/run_long_run_anchor_evaluation.py [--procs 4]

The plan and the rule were fixed first, in docs/long_run_anchor.md. Origins,
seeds, draws and paths are those of run_coverage_evaluation.py with the six
Covid dummies. Writes results/long_run_anchor.json. ``--time-only`` runs one
origin and prints nothing but the seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import run_external_comparison as ext  # noqa: E402
from run_coverage_evaluation import (  # noqa: E402
    FIRST_ORIGIN,
    LAGS,
    N_DRAWS,
    N_PATHS,
    SEED,
    TAUS,
    quantile_crps,
)
from run_rolling_evaluation import covid_dummies  # noqa: E402

from boe_var import analysis  # noqa: E402
from boe_var.bvar import BVAR, PosteriorDraw  # noqa: E402
from boe_var.data import COLUMNS, load_data  # noqa: E402
from boe_var.evaluation import (  # noqa: E402
    _ar1_forecast,
    _diebold_mariano,
    _drift_forecast,
    benjamini_hochberg,
    evaluation_code_version,
)
from boe_var.forecast import (  # noqa: E402
    log_to_simple_pct,
    shock_factor,
    unconditional_forecast,
)
from boe_var.long_run_anchor import (  # noqa: E402
    ANCHOR_HORIZON,
    CPI_TARGET_PCT,
    anchor_weights,
    check_target_known,
)

H, HX = 8, 12                 # published grid; extension
SPECS = {"published": None, "anchor_12q": ANCHOR_HORIZON, "sensitivity_8q": 8}
CPI, GDP, RATE = (COLUMNS.index(v) for v in ("cpisa", "uk_gdp", "bank_rate"))
LOSS_LIMIT = 1.02
PATH_SEED, PATH_DRAWS, PATH_H = 20260812, 6000, 14


def weighted_quantiles(paths, w) -> np.ndarray:
    """``analysis.weighted_quantile`` at every TAUS, sorting once."""
    n = paths.shape[0]
    flat = paths.reshape(n, -1)
    order = np.argsort(flat, axis=0)
    v = np.take_along_axis(flat, order, axis=0)
    ws = w[order]
    c = np.cumsum(ws, axis=0) - 0.5 * ws
    p = (c - c[0]) / (c[-1] - c[0])
    q = np.array([np.interp(TAUS, p[:, j], v[:, j]) for j in range(v.shape[1])])
    return q.reshape(*paths.shape[1:], len(TAUS))


def simulate(model, train, i, n_draws=N_DRAWS):
    """(n, 12, k) paths. Quarters 1-8 repeat run_coverage's random numbers."""
    k = train.shape[1]
    rng = np.random.default_rng(SEED)
    for _ in range(i):
        rng.standard_normal((n_draws * N_PATHS, H, k))
    z = np.concatenate([
        rng.standard_normal((n_draws * N_PATHS, H, k)),
        np.random.default_rng([SEED, i, 1]).standard_normal(
            (n_draws * N_PATHS, HX - H, k))], axis=1)
    out = np.empty((n_draws * N_PATHS, HX, k))
    draws = model.sample_posterior(n_draws, seed=SEED + len(train) - 1)
    for d, draw in enumerate(draws):
        rows = slice(d * N_PATHS, (d + 1) * N_PATHS)
        shocks = z[rows] @ shock_factor(draw.Sigma).T
        A, c = draw.Pi[:, : k * LAGS], draw.Pi[:, k * LAGS]
        x = np.tile(train[-1: -LAGS - 1: -1].ravel(), (N_PATHS, 1))
        for h in range(HX):
            new = x @ A.T + c + shocks[:, h]
            out[rows, h] = new
            x = np.hstack([new, x[:, :-k]])
    return out


def drift_quantiles(train) -> np.ndarray:
    d = np.diff(train, axis=0)
    h = np.arange(1, HX + 1)[:, None]
    sd = d.std(axis=0, ddof=1) * np.sqrt(h + h ** 2 / len(d))
    return _drift_forecast(train, HX)[..., None] + sd[..., None] * norm.ppf(TAUS)


def one_origin(i: int, n_draws: int = N_DRAWS) -> dict:
    df = load_data()
    y, D = df.to_numpy(dtype=float), covid_dummies(df.index)
    o, k = FIRST_ORIGIN + i, y.shape[1]
    check_target_known(df.index[o])
    train = y[: o + 1]
    actual = np.full((HX, k), np.nan)
    seen = y[o + 1: o + 1 + HX]
    actual[: len(seen)] = seen
    model = BVAR(train, lags=LAGS, dummies=D[: o + 1])
    mean = PosteriorDraw(Pi=model.B_post.T.copy(), Sigma=np.eye(k), lags=LAGS, k=k)
    point = unconditional_forecast(mean, train, horizons=HX)
    paths = simulate(model, train, i, n_draws)
    lagged = np.concatenate([np.broadcast_to(train[-4:], (len(paths), 4, k)), paths],
                            axis=1)
    infl = (lagged[:, 4:] - lagged[:, :-4])[:, :, [CPI]]
    past = np.vstack([train[-4:], actual])[:, CPI]
    act_infl = (past[4:] - past[:-4])[:, None]
    out = {"origin": str(df.index[o]), "err": {}, "crps": {}, "in68": {},
           "in90": {}, "infl_err": {}, "infl_crps": {}, "ess": {}, "infl12": {}}
    for name, horizon in SPECS.items():
        n = len(paths)
        w = np.full(n, 1.0 / n) if horizon is None else \
            anchor_weights(paths, train, horizon)
        shift = 0.0 if horizon is None else \
            np.tensordot(w, paths, axes=1) - paths.mean(axis=0)
        f = point + shift
        Q, Qi = weighted_quantiles(paths, w), weighted_quantiles(infl, w)
        at = {t: Q[..., TAUS.index(t)] for t in (0.05, 0.16, 0.84, 0.95)}
        fi = np.concatenate([train[-4:, CPI], f[:, CPI]])
        out["err"][name] = f - actual
        out["crps"][name] = np.where(np.isnan(actual), np.nan,
                                     quantile_crps(Q, actual))
        out["in68"][name] = (at[0.16] <= actual) & (actual <= at[0.84])
        out["in90"][name] = (at[0.05] <= actual) & (actual <= at[0.95])
        out["infl_err"][name] = (fi[4:] - fi[:-4])[:, None] - act_infl
        out["infl_crps"][name] = np.where(np.isnan(act_infl), np.nan,
                                          quantile_crps(Qi, act_infl))
        out["ess"][name] = 1.0 / float(np.sum(w ** 2)) / n
        out["infl12"][name] = float(w @ infl[:, ANCHOR_HORIZON - 1, 0])
    Qd = drift_quantiles(train)
    drift = _drift_forecast(train, HX)
    out["err"]["drift"] = drift - actual
    out["err"]["random_walk"] = np.tile(train[-1], (HX, 1)) - actual
    out["err"]["ar1"] = _ar1_forecast(train, HX) - actual
    out["crps"]["drift"] = np.where(np.isnan(actual), np.nan,
                                    quantile_crps(Qd, actual))
    return out


def rmse(e):
    return np.sqrt(np.nanmean(e ** 2, axis=0))


def ratios(err, crps, a, b, keep=slice(None)):
    """(horizons, k) RMSE and CRPS ratios of a to b on the chosen origins."""
    return (rmse(err[a][keep]) / rmse(err[b][keep]),
            np.nanmean(crps[a][keep], axis=0) / np.nanmean(crps[b][keep], axis=0))


def rule_block(r, c) -> dict:
    """Conditions 1 and 2 of docs/long_run_anchor.md from (horizon, k) ratios."""
    cells = {f"{name}_{v}_h{h + 1}": float(x[h, j])
             for name, x in (("rmse", r), ("crps", c))
             for v, j in (("cpisa", CPI), ("uk_gdp", GDP)) for h in range(4)}
    long = c[H - 1: HX, CPI]
    out = {"crps_cpisa_h8": round(float(long[0]), 4),
           "crps_cpisa_mean_h8_to_h12": round(float(long.mean()), 4),
           "better_long": bool(long[0] < 1 and long.mean() < 1),
           "worst_short_cell": max(cells, key=cells.get),
           "worst_short_ratio": round(max(cells.values()), 4),
           "no_short_loss": bool(max(cells.values()) <= LOSS_LIMIT)}
    out["holds"] = out["better_long"] and out["no_short_loss"]
    return out


def dm_grid(a, b, horizons=range(H)):
    """DM/HLN p-values and BH q-values on squared error, h1-h8."""
    p = np.array([_diebold_mariano(a[:, h], b[:, h], h + 1)[1] for h in horizons])
    return p, benjamini_hochberg(p.ravel()).reshape(p.shape)


def cells(x, names=COLUMNS):
    return {v: [None if not np.isfinite(t) else round(float(t), 4) for t in x[:, j]]
            for j, v in enumerate(names)}


def check_baseline(err, in68, in90) -> None:
    """The published spec here must be the committed one."""
    load = lambda f: json.load(open(os.path.join(ROOT, "results", f)))  # noqa: E731
    roll = load("rolling_evaluation.json")["production_spec"]["horizons"]
    cov = load("coverage_evaluation.json")["production_spec"]["coverage"]
    for h in range(H):
        for j, v in enumerate(COLUMNS):
            want = roll[h]["bvar_rmse_by_variable"][v]
            if not np.isclose(rmse(err["published"])[h, j], want, rtol=1e-8):
                raise SystemExit(f"baseline RMSE differs: {v} h{h + 1}")
            for lv, x in (("68", in68), ("90", in90)):
                got = x["published"][:, h, j].mean()
                if abs(got - cov[lv][f"h{h + 1}"][v]) > 6e-5:
                    raise SystemExit(f"baseline coverage differs: {v} h{h + 1}")


def current_path(n_draws=PATH_DRAWS) -> dict:
    """The published forecast and the same paths with the anchor."""
    import pandas as pd

    df = load_data()
    y = df.to_numpy(dtype=float)
    check_target_known(df.index[-1])
    rng = np.random.default_rng(PATH_SEED)
    pairs, w = ext.fit(df.loc[df.index <= pd.Period("2025Q3", "Q")], n_draws,
                       LAGS, PATH_SEED, rng)
    _, _, yoy, pw = ext.yoy_forecast(pairs, w, y, PATH_H, N_PATHS, rng)
    level = np.empty_like(yoy)
    for h in range(PATH_H):
        level[:, h] = yoy[:, h] + (y[h - 4] if h < 4 else level[:, h - 4])
    quarters = pd.period_range(df.index[-1] + 1, periods=PATH_H, freq="Q")
    out = {"origin": str(df.index[-1]), "seed": PATH_SEED, "draws": n_draws,
           "accepted_draws": len(pairs), "unit": "CPI and GDP: median "
           "four-quarter rate, per cent; Bank Rate: median level, per cent"}
    for name, horizon in SPECS.items():
        v = pw if horizon is None else anchor_weights(level, y, horizon, pw)
        a = analysis.aggregate(yoy, weights=v)
        b = analysis.aggregate(level, weights=v)
        out[name] = {str(q): {
            "cpi": round(float(log_to_simple_pct(a["median"][h, CPI])), 2),
            "cpi_68": [round(float(log_to_simple_pct(a[e][h, CPI])), 2)
                       for e in ("lo68", "hi68")],
            "gdp": round(float(log_to_simple_pct(a["median"][h, GDP])), 2),
            "bank_rate": round(float(b["median"][h, RATE]), 2),
        } for h, q in enumerate(quarters)}
    return out


def build(rows, path) -> dict:
    origins = [r["origin"] for r in rows]
    get = lambda key: {n: np.array([r[key][n] for r in rows])  # noqa: E731
                       for n in rows[0][key]}
    err, crps, in68, in90 = map(get, ("err", "crps", "in68", "in90"))
    ierr, icrps = get("infl_err"), get("infl_crps")
    check_baseline(err, in68, in90)
    keep = np.array([o != "2020Q2" for o in origins])
    specs = {}
    for name in SPECS:
        s = {"anchor_horizon": SPECS[name]}
        for b in ("drift", "random_walk", "ar1"):
            p, q = dm_grid(err[name], err[b])
            r = rmse(err[name]) / rmse(err[b])
            s[f"vs_{b}"] = {
                "rmse_ratio": cells(r), "dm_p": cells(p), "fdr_q": cells(q),
                "rmse_below_of_64": int((r[:H] < 1).sum()),
                "significantly_below_of_64": int(((r[:H] < 1) & (q < 0.05)).sum())}
        s["vs_drift"]["crps_ratio"] = cells(ratios(err, crps, name, "drift")[1])
        s["rmse"], s["crps"] = cells(rmse(err[name])), cells(
            np.nanmean(crps[name], axis=0))
        s["coverage"] = {lv: {
            "pooled": round(float(x[name][:, :H].mean()), 4),
            **{v: round(float(x[name][:, :H, j].mean()), 4)
               for j, v in enumerate(COLUMNS)}}
            for lv, x in (("68", in68), ("90", in90))}
        if name != "published":
            r, c = ratios(err, crps, name, "published")
            rx, cx = ratios(err, crps, name, "published", keep)
            p, q = dm_grid(err[name], err["published"])
            # The test squares its inputs, so the root of CRPS tests CRPS.
            pc, qc = dm_grid(np.sqrt(crps[name]), np.sqrt(crps["published"]))
            s["vs_published"] = {
                "rmse_ratio": cells(r), "crps_ratio": cells(c),
                "rmse_ratio_without_2020Q2_origin": cells(rx),
                "crps_ratio_without_2020Q2_origin": cells(cx),
                "dm_p_rmse": cells(p), "fdr_q_rmse": cells(q),
                "dm_p_crps": cells(pc), "fdr_q_crps": cells(qc),
                "significantly_better_crps_of_64": int(
                    ((c[:H] < 1) & (qc < 0.05)).sum()),
                "significantly_worse_crps_of_64": int(
                    ((c[:H] > 1) & (qc < 0.05)).sum())}
            half = {"origins_to_2019Q4": np.array([o <= "2019Q4" for o in origins]),
                    "origins_from_2020Q1": np.array([o > "2019Q4" for o in origins])}
            s["uk_cpi_crps_ratio_by_period"] = {
                n: cells(ratios(err, crps, name, "published", m)[1])["cpisa"]
                for n, m in half.items()}
            ri, ci = ratios(ierr, icrps, name, "published")
            s["four_quarter_cpi_inflation_vs_published"] = {
                "rmse_ratio": cells(ri, ["cpi"])["cpi"],
                "crps_ratio": cells(ci, ["cpi"])["cpi"]}
            ess = [r_["ess"][name] for r_ in rows]
            s["effective_share_of_paths"] = {
                "min": round(min(ess), 3), "median": round(float(np.median(ess)), 3)}
            s["rule_all_origins"], s["rule_without_2020Q2_origin"] = (
                rule_block(r, c), rule_block(rx, cx))
        specs[name] = s
    main = specs["anchor_12q"]
    met = main["rule_all_origins"]["holds"] and \
        main["rule_without_2020Q2_origin"]["holds"]
    df = load_data()
    return {
        "question": "Does tilting mean four-quarter UK CPI inflation to the 2% "
                    "target improve held-out forecasts?",
        "plan": "docs/long_run_anchor.md, committed before the first run",
        "target_pct": CPI_TARGET_PCT,
        "rule_met": bool(met),
        "note": "Lists run over horizons 1 to 12. Ratios below 1 favour the "
                "first forecast. Tests and q-values cover horizons 1 to 8. "
                "sensitivity_8q does not count towards the rule. The drift "
                "CRPS uses a normal distribution defined in the plan.",
        "sample_end": str(df.index[-1]), "origins": len(origins),
        "first_origin": origins[0], "last_origin": origins[-1],
        "origins_by_horizon": np.sum(~np.isnan(err["drift"][:, :, 0]),
                                     axis=0).tolist(),
        "seed": SEED, "draws": N_DRAWS, "paths_per_draw": N_PATHS,
        "mean_inflation_12q_ahead_by_origin": {
            o: round(float(log_to_simple_pct(r["infl12"]["published"])), 2)
            for o, r in zip(origins, rows)},
        "specs": specs,
        "uk_cpi_by_origin": {n: {
            "error": [[None if np.isnan(t) else round(float(t), 3) for t in e]
                      for e in err[n][:, :, CPI]],
            "crps": [[None if np.isnan(t) else round(float(t), 3) for t in e]
                     for e in crps[n][:, :, CPI]]} for n in SPECS},
        "current_forecast": path,
        "limitations": [
            "Revised data, not real time.",
            "The author knew UK inflation since 2012 when choosing the method.",
            "51 overlapping origins hold few independent episodes.",
        ],
        "code_version": evaluation_code_version(extra_paths=(
            os.path.abspath(__file__),
            os.path.join(ROOT, "src", "boe_var", "long_run_anchor.py"),
            os.path.join(HERE, "run_coverage_evaluation.py"))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--time-only", action="store_true")
    p.add_argument("--output",
                   default=os.path.join(ROOT, "results", "long_run_anchor.json"))
    args = p.parse_args()
    if args.time_only:
        t = time.time()
        one_origin(50)
        print(f"one origin: {time.time() - t:.1f} s")
        return
    n = len(load_data()) - H - 1 - FIRST_ORIGIN + 1
    with Pool(args.procs) as pool:
        path = pool.apply_async(current_path)
        rows = pool.map(one_origin, range(n), chunksize=1)
        report = build(rows, path.get())
    with open(args.output, "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    print("rule met:", report["rule_met"])


if __name__ == "__main__":
    main()
