#!/usr/bin/env python
"""Evidence for the open decision on the Minnesota tightness (docs/decisions.md).

Re-runs the published structural specification at several priors over many
seeds, so that a difference between priors can be told from simulation noise.
Evidence only: it writes nothing under results/ and changes no published run.

    python scripts/run_prior_tightness_evidence.py --part 0 16 --seeds 256 \
        --out part-0.json
    python scripts/run_prior_tightness_evidence.py --summary part-*.json
    python scripts/run_prior_tightness_evidence.py --optimum

The arms:

* ``published``: lam 0.2, the published prior.
* ``optimum``: lam 1.02, which maximises the marginal likelihood on the
  current data with everything else held at the published setting.
* ``glp_decay``: a prior variance that falls with the square of the lag, which
  we understand to be the choice of Giannone, Lenza and Primiceri (2015); not
  checked against their text. The published code squares the lag in the prior
  standard deviation, so its variance falls with the fourth power. lam 0.42
  maximises the marginal likelihood with the slower decay.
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


ARMS = {"published": (BVAR, 0.2), "optimum": (BVAR, 1.02),
        "glp_decay": (GLPDecayBVAR, 0.42)}
SEED_STEP = 1000  # seed i is the published seed + 1000 i, so seed 0 is it
GROUPS = {"global": analysis.WORLD_SHOCKS, "domestic": analysis.UK_SHOCKS}
SINGLES = {s: [SHOCKS.index(s)] for s in ("uk_demand", "uk_supply",
                                          "uk_monpol")}
TARGETS = {"uk_gdp": 0.40, "cpisa": 0.50}  # paper; tolerance 0.05 absolute
STATS = ("mean", "lo68", "hi68")


def model_for(cls, lam: float) -> BVAR:
    df = load_data()
    df = df.loc[(df.index >= pd.Period(ref.EST_START, "Q"))
                & (df.index <= pd.Period(ref.EST_END, "Q"))]
    return cls(df.to_numpy(float), lags=ref.LAGS,
               dummies=ref.covid_dummies(df.index), **(ref.HYPER | {"lam": lam}))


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
    return out


def optimum() -> None:
    from scipy.optimize import minimize_scalar

    for name, cls in (("published lag decay", BVAR),
                      ("slower lag decay", GLPDecayBVAR)):
        def lml(lam, cls=cls):
            return model_for(cls, lam).log_marginal_likelihood()
        r = minimize_scalar(lambda x: -lml(x), bounds=(0.05, 5),
                            method="bounded", options={"xatol": 1e-4})
        print(f"{name}: lam {r.x:.3f}, log marginal likelihood {-r.fun:.1f}; "
              f"at lam 0.2 {lml(0.2):.1f}")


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
    print(f"{len(seeds['published'])} seeds, {ref.DRAWS} draws each\n")
    x = {a: {k: np.array([rows[a][s][k] for s in seeds[a]])
             for k in rows[a][first]} for a in ARMS}
    print("| Quantity | " + " | ".join(
        f"{a}: average (one-seed sd), published seed" for a in ARMS)
        + " | optimum − published (standard error) |")
    print("|---" * (len(ARMS) + 2) + "|")
    for k in x["published"]:
        d = x["optimum"][k] - x["published"][k]
        print(f"| {k} | " + " | ".join(
            f"{v[k].mean():.4f} ({v[k].std(ddof=1):.4f}), "
            f"{rows[a][first][k]:.4f}" for a, v in x.items())
            + f" | {d.mean():+.4f} ({d.std(ddof=1) / len(d) ** .5:.4f}) |")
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--part", type=int, nargs=2, metavar=("I", "N"))
    p.add_argument("--seeds", type=int, default=256)
    p.add_argument("--draws", type=int, default=ref.DRAWS)
    p.add_argument("--out")
    p.add_argument("--summary", nargs="+")
    p.add_argument("--optimum", action="store_true")
    a = p.parse_args()
    if a.optimum:
        return optimum()
    if a.summary:
        return summary(a.summary)
    if not a.part or not a.out:
        p.error("--part needs --out")
    i, n = a.part
    seeds = [ref.SEED + SEED_STEP * j for j in range(i, a.seeds, n)]
    out = {arm: {str(s): one(arm, s, a.draws) for s in seeds} for arm in ARMS}
    with open(a.out, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()
