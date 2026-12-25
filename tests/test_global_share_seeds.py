"""results/global_share_seeds.*: the evidence that the share checks in
tests/test_validation.py do not pass by the luck of one seed."""

import importlib.util
import inspect
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mod():
    path = REPO / "scripts" / "run_global_share_seeds.py"
    spec = importlib.util.spec_from_file_location("run_global_share_seeds", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def committed():
    return json.loads((REPO / "results" / "global_share_seeds.json").read_text())


def test_the_table_and_the_summary_follow_from_the_seeds(mod, committed):
    part = {"code_version": committed["code_version"],
            "runs": {k: v["by_seed"] for k, v in committed["runs"].items()}}
    assert mod.summarise([part]) == committed
    md = (REPO / "results" / "global_share_seeds.md").read_text()
    assert md == mod.markdown(committed)


def test_the_file_is_not_stale(mod, committed):
    assert committed["code_version"] == mod.code_version(), (
        "the model code, this script or the data changed: rerun "
        "scripts/run_global_share_seeds.py on Actions")


def test_the_tested_statistic_passes_for_every_seed(committed):
    """The bands must also be at least four one-seed standard deviations away
    from the average, so a pass is not luck. The nightly UK GDP share does not
    meet that part: see the next test."""
    assert committed["runs"]["pull_request"]["seeds"] == 192
    assert committed["runs"]["nightly"]["seeds"] == 192
    for name, run in committed["runs"].items():
        for var, s in run["shares"].items():
            assert s["mean"]["passes"] == run["seeds"]
            if (name, var) != ("nightly", "uk_gdp"):
                assert _margin(s) > 4 * s["mean"]["one_seed_sd"]


def _margin(s):
    """Distance from the average to the nearer end of the band."""
    lo, hi = s["band"]
    return min(s["mean"]["average"] - lo, hi - s["mean"]["average"])


@pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="the average is 1.9 points above the 33% floor, 2.8 one-seed "
           "standard deviations; the standard is 4. It was 4 points before the "
           "lag decay was corrected (issue #57). The floor and the standard "
           "stay. See docs/decisions.md, 25 December 2026.")
def test_the_nightly_uk_gdp_share_is_well_inside_its_band(committed):
    s = committed["runs"]["nightly"]["shares"]["uk_gdp"]
    assert _margin(s) > 4 * s["mean"]["one_seed_sd"]


def test_the_bands_and_draws_are_the_ones_the_tests_use(mod):
    """Read from the test source, so the two cannot drift apart."""
    import conftest
    import test_validation as tv

    gate = inspect.getsource(
        tv.test_fevd_global_share_of_uk_gdp_and_cpi_in_paper_neighbourhood)
    assert "0.30 <= g_gdp <= 0.60" in gate and "0.30 <= g_cpi <= 0.60" in gate
    draws, _, bands = mod.RUNS["pull_request"]
    assert set(bands.values()) == {(0.30, 0.60)}
    assert f"n_draws={draws:_}" in Path(conftest.__file__).read_text()
    source = Path(tv.__file__).read_text()
    draws, _, bands = mod.RUNS["nightly"]
    assert f"n_draws={draws:_}" in source
    for i, name in (("I_GDP", "uk_gdp"), ("I_CPI", "uk_cpi")):
        lo, hi = bands[name]
        assert (f"{lo:.2f} <= weighted_global_shares[{i}] <= {hi:.2f}"
                in source)


def test_seed_one_is_the_gate_itself(committed, identified_many):
    """The script and the test fixture estimate the same thing."""
    from boe_var import analysis

    share = analysis.fevd_group_shares(
        identified_many.pairs, {"global": analysis.WORLD_SHOCKS},
        quarters_ahead=4)["global"]["mean"]
    row = committed["runs"]["pull_request"]["by_seed"][0]
    assert row["seed"] == 1
    assert share[7] == pytest.approx(row["uk_gdp"]["mean"], abs=1e-3)
    assert share[5] == pytest.approx(row["uk_cpi"]["mean"], abs=1e-3)
