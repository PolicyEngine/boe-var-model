"""results/prior_sensitivity.json: structural results under other priors
(issues #11 and #45). Hermetic apart from one 200-draw run."""

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import run_prior_sensitivity as m
    finally:
        sys.path.pop(0)
    return m


@pytest.fixture(scope="module")
def rep(mod):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import report_prior_sensitivity as m
    finally:
        sys.path.pop(0)
    return m


@pytest.fixture(scope="module")
def report():
    return json.loads((RESULTS / "prior_sensitivity.json").read_text())


def test_is_not_stale(mod, report):
    assert report["code_version"] == mod.code_version(), (
        "identification code or data changed: rerun every cell of "
        "scripts/run_prior_sensitivity.py on GitHub Actions")


def test_grid_and_settings(mod, report):
    assert report["lambdas"] == [0.2, 0.5, 1.04]
    assert report["mus"] == [0.3, 0.5, 1.0, 5.0]
    assert (report["draws"], report["seed"]) == (10_000, 20260812)
    assert list(report["cells"]) == mod.KEYS and len(mod.KEYS) == 12
    assert report["published"] == "lam0.2_mu1"


def test_published_cell_reproduces_the_committed_run(mod, report):
    base = report["cells"]["lam0.2_mu1"]
    assert base["accepted"] == 576
    assert mod.difference_from_reference(base) < mod.CHECK_TOL
    assert base["irf"]["world_supply"]["uk_gdp"]["h20"]["median"] \
        == pytest.approx(-0.052, abs=0.005)


def test_published_cell_has_the_committed_variance_shares(report):
    rows = {c["id"]: c["value"] for c in json.loads(
        (RESULTS / "evaluation.json").read_text())["checks"]}
    q4 = report["cells"]["lam0.2_mu1"]["fevd"]["q4"]
    for var, id_ in (("uk_gdp", "fevd_global_share_uk_gdp"),
                     ("cpisa", "fevd_global_share_uk_cpi")):
        assert q4[var]["global"]["mean"] == pytest.approx(rows[id_], abs=6e-4)


def test_variance_shares_add_up_in_every_cell(report):
    for cell in report["cells"].values():
        for by_var in cell["fevd"].values():
            for g in by_var.values():
                assert sum(g[n]["mean"] for n in (
                    "global", "domestic", "unidentified")) \
                    == pytest.approx(1, abs=1e-5)
                assert g["global"]["mean"] == pytest.approx(sum(
                    g[s]["mean"] for s in (
                        "world_demand", "world_supply", "world_energy")),
                    abs=1e-5)


def test_tags_and_text_follow_from_the_cells(rep, report):
    assert rep.retag(report) == report
    assert (RESULTS / "prior_sensitivity.md").read_text(encoding="utf-8") \
        == rep.markdown(report)
    # every statement describes the published run
    assert all(s["true_in_published_cell"] for s in report["statements"])


def test_margins_agree_with_the_statements(mod, rep, report):
    """A margin is positive exactly where its statement is true."""
    cells = report["cells"]
    for (text, test), s in zip(mod.STATEMENTS, report["statements"],
                               strict=True):
        assert s["statement"] == text
        for k, m in s["margins"].items():
            assert (m["margin"] > 0) == bool(test(cells[k])), (text, k)
            assert m["se"] > 0


def test_standard_errors_match_simulation(rep):
    """The factors for a mean, a median and a 68% edge, against repeated
    normal samples."""
    import numpy as np

    n, reps = 300, 4000
    x = np.random.default_rng(0).standard_normal((reps, n))
    got = {"mean": x.mean(axis=1), "median": np.median(x, axis=1),
           "lo68": np.quantile(x, 0.16, axis=1),
           "hi68": np.quantile(x, 0.84, axis=1)}
    cell, stats = {"ess": n}, {"lo68": -1.0, "hi68": 1.0}
    for stat, v in got.items():
        assert rep._se(cell, stats, stat) == pytest.approx(v.std(), rel=0.05)


@pytest.mark.parametrize("z, expected, close", [
    ((3, 4, 5), "holds across the grid", 0),
    ((3, 4, 1.9), "not resolved by the simulation", 1),
    ((3, 4, -1.9), "not resolved by the simulation", 1),
    ((3, 1, -2.1), "depends on the prior", 1),
    ((-3, -4, 1), "not resolved by the simulation", 1),
    ((1, -1, 0.5), "not resolved by the simulation", 3)])
def test_tag_rule(rep, z, expected, close):
    label, cells = rep.tag(dict(enumerate(z)))
    assert (label, len(cells)) == (expected, close)


def test_one_contrary_cell_changes_the_tag(rep, report):
    cells = copy.deepcopy(report["cells"])
    assert rep.tag_statements(cells)[0]["tag"] == rep.HOLDS
    s = cells["lam1.04_mu5"]["irf"]["uk_monpol"]["uk_gdp"]["h8"]
    for k in s:
        s[k] += 0.3
    row = rep.tag_statements(cells)[0]
    assert row["tag"] == rep.DEPENDS
    assert row["false_in"] == ["lam1.04_mu5"]
    # the same reversal inside the noise settles nothing
    for k in s:
        s[k] -= s["median"] - 0.001 if k != "median" else 0
    s["median"] = 0.001
    assert rep.tag_statements(cells)[0]["tag"] == rep.UNRESOLVED


def test_restricted_impact_signs_are_marked_as_imposed(report):
    for s in report["response_signs"]:
        if s["imposed"]:
            assert s["h"] == 0 and s["tag"] == "holds across the grid"


def test_assemble_rejects_a_cell_from_other_code(mod, report):
    cells = {k: dict(copy.deepcopy(c), draws=10_000, seed=20260812,
                     code_version=mod.code_version())
             for k, c in report["cells"].items()}
    assert mod.assemble(cells)["cells"] == report["cells"]
    cells["lam0.5_mu5"]["code_version"] = "other"
    with pytest.raises(SystemExit, match="different code"):
        mod.assemble(cells)
    del cells["lam0.5_mu5"]
    with pytest.raises(SystemExit, match="missing"):
        mod.assemble(cells)


def test_a_small_run_changes_only_the_prior(mod):
    a = mod.run_cell(0.2, 1.0, n_draws=200)
    b = mod.run_cell(1.04, 0.3, n_draws=200)
    assert a["accepted"] > 0 and b["accepted"] > 0
    assert a["irf"].keys() == b["irf"].keys()
    assert a["log_marginal_likelihood"] != b["log_marginal_likelihood"]
