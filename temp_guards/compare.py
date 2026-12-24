"""identify() before and after the condition limit, on the same draws."""
import os, sys
sys.path[:0] = ["src", "scripts", "temp_guards"]
import numpy as np, pandas as pd
import importlib.util
from boe_var import identification as new
spec = importlib.util.spec_from_file_location("boe_var.identification_before", "temp_guards/identification_before.py")
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
from boe_var.bvar import BVAR
from boe_var.data import load_data
from run_irf_reference import covid_dummies
df = load_data()
runs = [("published replication", 10000, 20260812, 20260813, "2025Q1", .2, 1.), ("forecast comparison", 6000, 20260812, 20260812, "2025Q1", .2, 1.),
        ("forecast comparison, pre-Covid", 6000, 20260812, 20260812, "2019Q4", .2, 1.), ("forecast revision", 6000, 0, 0, "2025Q1", .2, 1.)]
runs += [(f"hosted seed, {n} draws", n, 0, 0, "2025Q1", .2, 1.) for n in (2000, 4500, 10000)]
runs += [(f"grid lam {l} mu {m}", 10000, 20260812, 20260813, "2025Q1", l, m) for l in (.2, .5, 1.04) for m in (.3, .5, 1., 5.)]
for name, n, s, r, end, lam, mu in runs:
    d = df.loc[pd.Period("1992Q1", "Q"):pd.Period(end, "Q")]
    post = BVAR(d.to_numpy(float), lags=4, dummies=covid_dummies(d.index), lam=lam, mu=mu, theta=1.).sample_posterior(n, seed=s)
    a = old.identify(post, rng=np.random.default_rng(r)); b = new.identify(post, rng=np.random.default_rng(r))
    same = len(a) == len(b) and all(x[0] is y[0] and np.array_equal(x[1], y[1]) and x[2] == y[2] for x, y in zip(a, b))
    print(f"{name}: accepted {len(a)} -> {len(b)}, dropped {new.identify.last_diagnostics['degenerate_weights']}, "
          f"draws, matrices and weights bit-identical: {same}, max cond all {max(np.linalg.cond(x.Sigma) for x in post):.0f}, "
          f"accepted {max(np.linalg.cond(x[0].Sigma) for x in b):.0f}", flush=True)
