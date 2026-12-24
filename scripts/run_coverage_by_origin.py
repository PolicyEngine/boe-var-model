"""Per-origin band scores behind results/coverage_evaluation.json.

    uv run python scripts/run_coverage_by_origin.py

Writes results/coverage_by_origin.json. The coverage file commits only
averages over origins, and a bootstrap interval that respects overlapping
forecast windows needs the score at each origin. This runs the same function
(`run_coverage_evaluation.run_coverage`) at the same settings, for the
published specification (six Covid dummies), on series levels.

`stretch[level][origin][horizon][variable]` is the factor by which the band's
half-width would have to be scaled for the outturn to sit on its edge, so the
outturn is inside the band exactly when the value is at most 1.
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

import run_coverage_evaluation as cov  # noqa: E402

from boe_var.data import COLUMNS, load_data  # noqa: E402
from boe_var.evaluation import evaluation_code_version  # noqa: E402

OUT = os.path.join(ROOT, "results", "coverage_by_origin.json")
COVID = ("2020Q1", "2021Q2")


def code_version() -> str:
    return evaluation_code_version(extra_paths=(
        os.path.join(HERE, "run_coverage_evaluation.py"),
        os.path.abspath(__file__),
    ))


def build() -> dict:
    df = load_data()
    dummies = np.column_stack([
        (df.index == q).astype(float)
        for q in pd.period_range(*COVID, freq="Q")])
    record: dict = {}
    _, n = cov.run_coverage(df.to_numpy(float), dummies=dummies, record=record)
    first = cov.FIRST_ORIGIN
    return {
        "method": "band stretch per origin, horizon and variable for the "
                  "published specification; inside the band when <= 1",
        "source": "scripts/run_coverage_evaluation.py, run_coverage, at the "
                  "settings of results/coverage_evaluation.json",
        "basis": "series levels in transformed model units",
        "covid_dummies": "-".join(COVID),
        "origins": [str(q) for q in df.index[first:first + int(n[0])]],
        "horizons": list(range(1, cov.HORIZONS + 1)),
        "variables": list(COLUMNS),
        "draws_per_origin": cov.N_DRAWS,
        "paths_per_draw": cov.N_PATHS,
        "seed": cov.SEED,
        "code_version": code_version(),
        "stretch": {str(lv): np.round(S, 6).tolist()
                    for lv, S in record["stretch"].items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default=OUT)
    args = ap.parse_args()
    with open(args.output, "w") as f:
        json.dump(build(), f)
        f.write("\n")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
