#!/usr/bin/env python
"""Find tests whose result depends on the random seed they were written with.

Runs the whole test suite once per offset. In each run every whole-number seed
given to ``numpy.random.default_rng`` is moved by that offset, so every test
sees different random numbers. A test that passes in some runs and fails in
others is testing luck, or pins a number that belongs to one seed.

Not moved: seeds given as a list, and ``random_state`` arguments to scipy. A
test that draws only through those looks stable here whatever its result.

    python scripts/scan_test_seeds.py --offsets 1 12 --out part.json
    python scripts/scan_test_seeds.py --offsets 1 40 --tests tests/test_bvar.py
    python scripts/scan_test_seeds.py --assemble part-*.json
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEEP = 20180101  # identification._REF_CACHE: a fixed matrix, not a draw


# --- pytest plugin: loaded in the child run with ``-p scan_test_seeds`` ------

def pytest_configure(config):
    import numpy as np

    offset = int(os.environ["SEED_OFFSET"])
    original = np.random.default_rng

    def shifted(seed=None):
        if isinstance(seed, (int, np.integer)) and seed != KEEP:
            seed = int(seed) + offset
        return original(seed)

    np.random.default_rng = shifted


def pytest_runtest_logreport(report):
    if report.failed or report.when == "call":
        RESULTS[report.nodeid] = [
            report.outcome, str(report.longrepr)[-300:] if report.failed else ""]


def pytest_sessionfinish(session):
    Path(os.environ["SEED_OUT"]).write_text(json.dumps(RESULTS))


RESULTS: dict = {}


# --- driver ------------------------------------------------------------------

def run(offset: int, tests: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "r.json"
        env = os.environ | {
            "SEED_OFFSET": str(offset * 1000), "SEED_OUT": str(out),
            "PYTHONPATH": str(HERE)}
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--runslow",
             "-p", "scan_test_seeds", "-p", "no:cacheprovider", *tests],
            cwd=HERE.parent, env=env, stdout=subprocess.DEVNULL, check=False)
        if not out.exists() or not out.stat().st_size:
            raise SystemExit(f"offset {offset}: pytest wrote no results")
        return json.loads(out.read_text())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offsets", nargs=2, type=int, metavar=("FIRST", "COUNT"))
    p.add_argument("--tests", nargs="+", default=[])
    p.add_argument("--out", default="part.json")
    p.add_argument("--assemble", nargs="+")
    a = p.parse_args()
    if a.offsets:
        first, count = a.offsets
        Path(a.out).write_text(json.dumps(
            {str(k): run(k, a.tests) for k in range(first, first + count)}))
        return
    runs = {}
    for f in a.assemble:
        text = Path(f).read_text()
        if not text.strip():
            raise SystemExit(f"{f} is empty")
        runs |= json.loads(text)
    if not runs or not all(runs.values()):
        raise SystemExit("a file or a run holds no test results")
    fails, example = Counter(), {}
    for r in runs.values():
        for test, (outcome, why) in r.items():
            if outcome == "failed":
                fails[test] += 1
                example.setdefault(test, why)
    print(f"{len(runs)} runs, {len(next(iter(runs.values())))} tests, "
          f"{len(fails)} fail at least once")
    for test, n in fails.most_common():
        print(f"{n:>4}  {test}\n      {' '.join(example[test].split())[-220:]}")


if __name__ == "__main__":
    main()
