#!/usr/bin/env python
"""Evidence for the open decision on the Minnesota prior (docs/decisions.md).

Runs three priors through the published structural specification, over many
seeds, and through the committed forecast evaluations. Evidence only: it
writes nothing under results/ and changes no published run.

    python scripts/run_prior_tightness_evidence.py --optimum
    python scripts/run_prior_tightness_evidence.py --part 0 16 --out part-0.json
    python scripts/run_prior_tightness_evidence.py --summary part-*.json
    python scripts/run_prior_tightness_evidence.py --forecast B 0 --out B-0.json
    python scripts/run_prior_tightness_evidence.py --forecast-summary ?-*.json

The priors differ in how fast they shrink distant lags and in how tight they
are overall (lam). Giannone, Lenza and Primiceri (2015), which the paper says
it follows, let the prior variance fall with the square of the lag (ECB Working
Paper 1494, p. 11), so the standard deviation is lam / lag. The published code
uses lam / lag^2.

* ``A``: lam / lag^2 with lam 0.2, the published prior.
* ``B``: lam / lag with lam 0.2.
* ``C``: lam / lag with lam 0.42, which maximises the marginal likelihood of
  the structural specification under that decay.
* ``D``: B, with each variable's scale taken without the Covid quarters.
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

import run_irf_reference as ref  # noqa: E402

from boe_var import analysis  # noqa: E402
from boe_var.bvar import BVAR  # noqa: E402
from boe_var.data import load_data  # noqa: E402
from boe_var.identification import (  # noqa: E402
    SHOCKS,
    VARIABLES,
    ess,
    identify,
)


class GLPDecayBVAR(BVAR):
    """Prior standard deviation proportional to 1/lag instead of 1/lag^2."""

    def _prior_dummies(self, s):
        Y, X = super()._prior_dummies(s)
        for lag in range(1, self.lags + 1):
            X[(lag - 1) * self.k:lag * self.k] /= lag
        return Y, X


class CovidFreeScalesBVAR(GLPDecayBVAR):
    """Also takes each AR(1) scale without the quarters that have a dummy."""

    def _prior_dummies(self, s):
        if self.dummies is not None:
            y = self.y
            s = np.empty(self.k)
            for i in range(self.k):
                Z = np.column_stack([np.ones(len(y) - 1), y[:-1, i],
                                     self.dummies[1:]])
                b, _, rank, _ = np.linalg.lstsq(Z, y[1:, i], rcond=None)
                e = y[1:, i] - Z @ b
                s[i] = np.sqrt(e @ e / (len(e) - rank))
        return super()._prior_dummies(s)


# the forecast scripts use no dummy-initial-observation prior (theta None); the
# structural run sets theta 1. "+theta" gives the forecasts the structural prior.
ARMS = {"A": (BVAR, 0.2), "B": (GLPDecayBVAR, 0.2), "C": (GLPDecayBVAR, 0.42),
        "D": (CovidFreeScalesBVAR, 0.2)}
SEED_STEP = 1000  # seed i is the published seed + 1000 i, so seed 0 is it
GROUPS = {"global": analysis.WORLD_SHOCKS, "domestic": analysis.UK_SHOCKS}
SINGLES = {s: [SHOCKS.index(s)] for s in ("uk_demand", "uk_supply",
                                          "uk_monpol")}
TARGETS = {"uk_gdp": 0.40, "cpisa": 0.50}  # paper; tolerance 0.05 absolute
STATS = ("mean", "lo68", "hi68")


def model_for(cls, lam: float, end: str = ref.EST_END) -> BVAR:
    df = load_data()
    df = df.loc[(df.index >= pd.Period(ref.EST_START, "Q"))
                & (df.index <= pd.Period(end, "Q"))]
    dummies = ref.covid_dummies(df.index) if end > "2020" else None
    return cls(df.to_numpy(float), lags=ref.LAGS, dummies=dummies,
               **(ref.HYPER | {"lam": lam}))


def one(arm: str, seed: int, draws: int = ref.DRAWS) -> dict:
    model = model_for(*ARMS[arm])
    kept = identify(model.sample_posterior(draws, seed=seed),
                    rng=np.random.default_rng(seed + 1), target_accepted=draws)
    pairs = [(d, B) for d, B, _ in kept]
    w = np.array([t[2] for t in kept], dtype=float)
    out = {"accepted": len(kept), "ess": float(ess(w)),
           "log_marginal_likelihood": float(model.log_marginal_likelihood())}
    w /= w.sum()
    shares = analysis.fevd_group_shares(pairs, GROUPS | SINGLES, 4, weights=w)
    for var in TARGETS:
        i = VARIABLES.index(var)
        for g, b in shares.items():
            for s in STATS:
                out[f"{var}|{g}|{s}"] = float(b[s][i])
    bands = analysis.irf_bands(pairs, ref.HORIZONS, weights=w)
    irf = {shock: {v: {s: (bands[s][i, SHOCKS.index(shock)]
                           * ref.UNIT_SCALE[v]).tolist()
                       for s in ("median", "lo68", "hi68", "lo90", "hi90")}
                   for i, v in enumerate(VARIABLES)}
           for shock in ref.IDENTIFIED}
    cmp_ = ref.compare(irf, ref.load_paper())
    out["inside_68"] = cmp_["share_inside_68"]
    out["inside_90"] = cmp_["share_inside_90"]
    # +100bp: the median response over the median Bank Rate impact, as the
    # published figures are scaled
    mp = irf["uk_monpol"]
    impact = mp["bank_rate"]["median"][0]
    out["bank_rate_impact_bp"] = impact
    for var in TARGETS:
        for h in (8, 20):
            out[f"{var}|per100bp|h{h}"] = mp[var]["median"][h] * 100 / impact
    # the raw response to a one-standard-deviation policy shock
    for var in ("bank_rate", *TARGETS):
        for h in ref.REPORT_HORIZONS:
            for s in ("median", "lo68", "hi68"):
                out[f"{var}|1sd|h{h}|{s}"] = mp[var][s][h]
    # the same per percentage point of Bank Rate, draw by draw: over the impact
    # rise, and over the cumulative rise from quarter 0 to h (percent per
    # percentage-point-quarter of extra Bank Rate)
    j = SHOCKS.index("uk_monpol")
    r = np.stack([analysis.irf(d, B, ref.HORIZONS)[:, j] for d, B in pairs])
    rate = r[:, VARIABLES.index("bank_rate")]
    path = np.cumsum(rate, axis=1)
    out["cumulative_rate_not_positive|h8"] = float(w[path[:, 8] <= 0].sum())
    out["cumulative_rate_not_positive|h20"] = float(w[path[:, 20] <= 0].sum())
    # path can be near zero or negative on a draw, so the ratio of medians is
    # given as well as the draw-by-draw ratio
    total = analysis.aggregate(path, weights=w)["median"]
    for var in TARGETS:
        y = r[:, VARIABLES.index(var)]
        for h in (8, 20):
            out[f"cumulative_rate|h{h}"] = float(total[h])
            out[f"{var}|pp_quarter_medians|h{h}"] = float(
                mp[var]["median"][h] / total[h])
        for h in (8, 20):
            for name, x in (("100bp_by_draw", rate[:, 0]),
                            ("pp_quarter", path[:, h])):
                b = analysis.aggregate(y[:, h] / x, weights=w)
                for s in ("median", "lo68", "hi68"):
                    out[f"{var}|{name}|h{h}|{s}"] = float(b[s])
    return out


def optimum() -> None:
    from scipy.optimize import minimize_scalar

    for name, cls, end in (
            ("lam / lag^2", BVAR, ref.EST_END),
            ("lam / lag", GLPDecayBVAR, ref.EST_END),
            ("lam / lag", GLPDecayBVAR, "2019Q4"),
            ("lam / lag", GLPDecayBVAR, "2011Q4"),
            ("lam / lag, Covid-free scales", CovidFreeScalesBVAR,
             ref.EST_END)):
        def lml(lam, cls=cls, end=end):
            return model_for(cls, lam, end).log_marginal_likelihood()
        r = minimize_scalar(lambda x: -lml(x), bounds=(0.05, 5),
                            method="bounded", options={"xatol": 1e-4})
        print(f"{name}, to {end}: lam {r.x:.3f}, log marginal likelihood "
              f"{-r.fun:.1f}; at lam 0.2 {lml(0.2):.1f}")


def order(row: dict, var: str) -> str:
    return " > ".join(sorted(SINGLES, key=lambda s: -row[f"{var}|{s}|mean"]))


def summary(paths: list[str]) -> None:
    rows: dict = {a: {} for a in ARMS}
    for path in paths:
        with open(path) as f:
            for arm, by_seed in json.load(f).items():
                rows[arm] |= by_seed
    seeds = {a: sorted(r, key=int) for a, r in rows.items()}
    if len({tuple(s) for s in seeds.values()}) != 1:
        raise SystemExit("the arms have different seeds")
    first = str(ref.SEED)
    print(f"{len(seeds['A'])} seeds, {ref.DRAWS} draws each\n")
    x = {a: {k: np.array([rows[a][s][k] for s in seeds[a]])
             for k in rows[a][first]} for a in ARMS}
    print("| Quantity | " + " | ".join(
        f"{a}: average (one-seed sd), published seed" for a in ARMS)
        + "".join(f" | {a} − A (standard error)" for a in list(ARMS)[1:])
        + " |")
    print("|---" * 2 * len(ARMS) + "|")
    for k in x["A"]:
        cells = [f"{v[k].mean():.4f} ({v[k].std(ddof=1):.4f}), "
                 f"{rows[a][first][k]:.4f}" for a, v in x.items()]
        for a in list(ARMS)[1:]:
            d = x[a][k] - x["A"][k]
            cells.append(f"{d.mean():+.4f} "
                         f"({d.std(ddof=1) / len(d) ** .5:.4f})")
        print(f"| {k} | " + " | ".join(cells) + " |")
    print()
    for a in ARMS:
        for var, target in TARGETS.items():
            v = x[a][f"{var}|global|mean"]
            ok = np.abs(v - target) <= 0.05
            orders = [order(rows[a][s], var) for s in seeds[a]]
            print(f"{a}, {var}: global share within 0.05 of {target} in "
                  f"{ok.sum()} of {len(ok)} seeds; published seed "
                  f"{rows[a][first][f'{var}|global|mean']:.4f}; order of UK "
                  f"shocks " + str({o: orders.count(o)
                                    for o in sorted(set(orders))}))


def forecast(arm: str, seed_index: int) -> dict:
    """The committed coverage and rolling evaluations with one prior.

    Neither script is edited: each builds ``BVAR(train, ...)`` by name, so that
    name is swapped, as scripts/run_lambda_sensitivity.py does.
    """
    import contextlib
    import functools
    import io
    import tempfile

    import build_evaluation as ev
    import run_coverage_evaluation as cov
    import run_rolling_evaluation as rolling

    import boe_var.evaluation as evaluation

    cls, lam = ARMS[arm[0]]
    theta = ref.HYPER["theta"] if arm.endswith("+theta") else None
    cov.BVAR = evaluation.BVAR = functools.partial(cls, lam=lam, theta=theta)
    df = load_data()
    record: dict = {}
    yoy: dict = {}
    _, n = cov.run_coverage(
        df.to_numpy(float), seed=cov.SEED + SEED_STEP * seed_index,
        dummies=ref.covid_dummies(df.index), record=record, yoy=yoy)
    out = {"arm": arm, "seed_index": seed_index, "origins": int(n[0]),
           "crps": cov.quantile_crps(record["quantiles"],
                                     record["actual"]).tolist()}
    inside = ev.inside_arrays(
        {"stretch": {k: v for k, v in
                     ((str(lv), S) for lv, S in record["stretch"].items())}})
    out["coverage"] = {k: float(np.nanmean(v)) for k, v in inside.items()}
    out["interval"] = {k: ev.coverage_interval(v) for k, v in inside.items()}
    out["coverage_yoy"] = {
        str(lv): float(np.mean(yoy["hits"][lv] / np.asarray(n)[:, None]))
        for lv in (68, 90)}
    taus = list(cov.TAUS)
    Q = record["quantiles"]
    out["width90"] = (Q[..., taus.index(0.95)]
                      - Q[..., taus.index(0.05)]).mean(axis=(0, 1)).tolist()
    if seed_index == 0:  # the point forecasts use no random numbers
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rolling.json")
            argv, sys.argv = sys.argv, ["rolling", "--output", path]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    rolling.main()
            finally:
                sys.argv = argv
            with open(path) as f:
                rows_ = json.load(f)["production_spec"]["horizons"]
        r = np.array([list(h["relative_rmse_vs_drift_by_variable"].values())
                      for h in rows_])
        q = np.array([list(h["dm_pvalue_vs_drift_by_variable_fdr_q"].values())
                      for h in rows_], dtype=float)
        out["rmse"] = {"below_1": int((r < 1).sum()),
                       "below_1_and_significant": int(((r < 1)
                                                       & (q < 0.05)).sum()),
                       "smallest_q": float(np.nanmin(q)),
                       "median_ratio": float(np.median(r)),
                       "ratios": r.tolist()}
    return out


def forecast_summary(paths: list[str]) -> None:
    import build_evaluation as ev
    import run_coverage_evaluation as cov

    names = [a + t for t in ("", "+theta") for a in ARMS]
    runs: dict = {a: {} for a in names}
    for path in paths:
        with open(path) as f:
            r = json.load(f)
        runs[r["arm"]][r["seed_index"]] = r
    print("seeds:", {a: sorted(r) for a, r in runs.items()})
    crps = {a: np.mean([r["crps"] for r in v.values()], axis=0)
            for a, v in runs.items()}  # (origins, horizons, variables)
    for a, v in runs.items():
        first = v[0]
        for k in first["coverage"]:
            x = [r["coverage"][k] for r in v.values()]
            print(f"{a} {k}: committed seed {first['coverage'][k]:.4f} "
                  f"{first['interval'][k]}, average {np.mean(x):.4f}, "
                  f"range {min(x):.4f} to {max(x):.4f}, intervals "
                  f"{[r['interval'][k] for r in v.values()]}")
        for lv in ("90", "68"):
            print(f"{a} year on year {lv}: "
                  f"{np.mean([r['coverage_yoy'][lv] for r in v.values()]):.4f}")
        print(a, {k: w for k, w in first["rmse"].items() if k != "ratios"})
        w = np.mean([np.divide(r["width90"], runs["A"][i]["width90"])
                     for i, r in v.items()], axis=0)
        print(a, "90% width / A", w.round(3), round(float(w.mean()), 3))
    rng = np.random.default_rng(0)
    T = len(crps["A"])
    for a, base in [(a, "A") for a in names[1:]] + [
            (x + t, "B" + t) for x in "CD" for t in ("", "+theta")]:
        def ratio(idx, a=a, base=base):
            # variable by horizon, then averaged, as lambda_sensitivity does
            return (crps[a][idx].mean(axis=0)
                    / crps[base][idx].mean(axis=0)).mean(axis=0)
        point = ratio(np.arange(T))
        blocks = -(-T // ev.BLOCK)
        boot = []
        for _ in range(ev.REPS):
            start = rng.integers(0, T - ev.BLOCK + 1, blocks)
            idx = (start[:, None] + np.arange(ev.BLOCK)).ravel()[:T]
            r = ratio(idx)
            boot.append([*r, r.mean()])
        lo, hi = np.percentile(boot, [5, 95], axis=0)
        one_seed = [np.mean([np.mean(np.mean(r["crps"], axis=0)[:, j]
                                     / np.mean(runs[base][i]["crps"],
                                               axis=0)[:, j])
                             for j in range(len(VARIABLES))])
                    for i, r in runs[a].items()]
        for j, name in enumerate([*VARIABLES, "average"]):
            p_ = point[j] if j < len(VARIABLES) else point.mean()
            print(f"CRPS {a}/{base} {name}: {p_:.3f} "
                  f"[{lo[j]:.3f}, {hi[j]:.3f}]")
        out = [(ratio(np.arange(T) != i).mean(), i) for i in range(T)]
        first = load_data().index[cov.FIRST_ORIGIN]
        (lo1, i), (hi1, j) = min(out), max(out)
        print(f"CRPS {a}/{base} average, leaving out one origin: {lo1:.3f} "
              f"(without {first + i}) to {hi1:.3f} (without {first + j})")
        print(f"CRPS {a}/{base} average, one seed: {min(one_seed):.4f} to "
              f"{max(one_seed):.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--part", type=int, nargs=2, metavar=("I", "N"))
    p.add_argument("--seeds", type=int, default=256)
    p.add_argument("--draws", type=int, default=ref.DRAWS)
    p.add_argument("--out")
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--summary", nargs="+")
    p.add_argument("--optimum", action="store_true")
    p.add_argument("--forecast", nargs=2, metavar=("PRIOR", "SEED_INDEX"))
    p.add_argument("--forecast-summary", nargs="+")
    a = p.parse_args()
    if a.forecast:
        out = forecast(a.forecast[0], int(a.forecast[1]))
        with open(a.out, "w") as f:
            json.dump(out, f)
        return None
    if a.forecast_summary:
        return forecast_summary(a.forecast_summary)
    if a.optimum:
        return optimum()
    if a.summary:
        return summary(a.summary)
    if not a.part or not a.out:
        p.error("--part needs --out")
    i, n = a.part
    seeds = [ref.SEED + SEED_STEP * j for j in range(i, a.seeds, n)]
    out = {arm: {str(s): one(arm, s, a.draws) for s in seeds}
           for arm in a.arms}
    with open(a.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
