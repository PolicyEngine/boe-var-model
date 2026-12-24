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
    assert base["accepted"] == 731
    assert mod.difference_from_reference(base) < mod.CHECK_TOL
    assert base["irf"]["world_supply"]["uk_gdp"]["h20"]["median"] \
        == pytest.approx(-0.11, abs=0.005)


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


def test_tags_and_text_follow_from_the_cells(mod, report):
    assert report["statements"] == mod.tag_statements(report["cells"])
    assert report["response_signs"] == mod.tag_signs(report["cells"])
    assert (RESULTS / "prior_sensitivity.md").read_text(encoding="utf-8") \
        == mod.markdown(report)
    # every statement describes the published run
    assert all(s["true_in_published_cell"] for s in report["statements"])


def test_one_contrary_cell_is_enough_to_change_the_tag(mod, report):
    cells = copy.deepcopy(report["cells"])
    text = mod.STATEMENTS[0][0]
    for c in cells.values():
        for h in (4, 8, 20):
            c["irf"]["uk_monpol"]["uk_gdp"][f"h{h}"]["median"] = -0.1
    assert mod.tag_statements(cells)[0]["tag"] == mod.HOLDS
    cells["lam1.04_mu5"]["irf"]["uk_monpol"]["uk_gdp"]["h8"]["median"] = 0.1
    row = mod.tag_statements(cells)[0]
    assert row["statement"] == text and row["tag"] == mod.DEPENDS
    assert row["false_in"] == ["lam1.04_mu5"]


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
