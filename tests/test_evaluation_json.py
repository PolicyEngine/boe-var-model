"""results/evaluation.json: the rows PolicyEngine/macro reads for this model.

Hermetic: everything is recomputed from committed files.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

# id -> role, as fixed by evaluation/registry.json in PolicyEngine/macro
# (24 December 2026). A change there has to be made here on purpose.
REGISTRY = {
    "rmse_vs_random_walk": "held_out",
    "coverage_90_raw": "held_out",
    "coverage_68_raw": "held_out",
    "coverage_90_split_sample": "held_out",
    "band_factor_full_sample": "calibration_target",
    "fevd_global_share_uk_gdp": "held_out",
    "fevd_global_share_uk_cpi": "held_out",
    "fevd_domestic_share_uk_gdp": "held_out",
    "fevd_domestic_share_uk_cpi": "held_out",
    "irf_medians_vs_paper": "figure_read",
    "sign_zero_restrictions": "by_construction",
}


def _script(name):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        return __import__(name)
    finally:
        sys.path.pop(0)


def _load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def mod():
    return _script("build_evaluation")


@pytest.fixture(scope="module")
def checks():
    return {c["id"]: c for c in _load("evaluation.json")["checks"]}


def test_committed_file_is_what_the_script_builds(mod):
    assert (RESULTS / "evaluation.json").read_text(encoding="utf-8") \
        == mod.render()


def test_every_registry_check_is_present_once_with_its_role():
    rows = _load("evaluation.json")["checks"]
    assert len(rows) == len(REGISTRY)
    assert {c["id"]: c["role"] for c in rows} == REGISTRY


def test_rows_have_the_contract_fields_and_give_no_verdict(checks):
    for c in checks.values():
        assert {"id", "role", "value", "unit", "interval", "benchmark",
                "evidence", "note"} <= set(c)
        assert not {"verdict", "pass", "status"} & set(c)
        assert (REPO / c["evidence"]["path"]).exists()
        assert (REPO / c["evidence"]["test"].split("::")[0]).exists()
        b = c["benchmark"]
        assert b["kind"] in {"point", "range", "nominal", "none"}
        assert b["quote"] is None or len(b["quote"].split()) <= 15


def test_published_benchmarks_say_where_the_number_is(checks):
    for id_, value in (("fevd_global_share_uk_gdp", 0.40),
                       ("fevd_global_share_uk_cpi", 0.50),
                       ("fevd_domestic_share_uk_gdp", 0.40),
                       ("fevd_domestic_share_uk_cpi", 0.40)):
        b = checks[id_]["benchmark"]
        assert b["value"] == value and f"{value:.0%}" in b["quote"]
        assert "p. 15" in b["locator"] and b["url"] and b["opened"]
        assert b["approx"] is False


def test_figure_read_row_is_marked_approximate(checks):
    assert checks["irf_medians_vs_paper"]["benchmark"]["approx"] is True


def test_no_forecast_beats_the_drifting_random_walk_after_adjustment(checks):
    c = checks["rmse_vs_random_walk"]
    drift = _load("rolling_evaluation.json")["multiplicity"][
        "production_spec"]["drift"]
    assert drift["tests"] == 64 and c["unit"] == "forecasts out of 64"
    assert c["value"] == drift["n_q_below_0.05"] == 0
    assert f"smallest q is {drift['min_q']:.3f}" in c["note"]


def test_benchmark_numbers_are_the_registry_ones(checks):
    """PolicyEngine/macro rejects a benchmark that differs from its own."""
    got = {i: (c["benchmark"]["kind"], c["benchmark"]["value"])
           for i, c in checks.items() if c["role"] == "held_out"}
    assert got == {
        "rmse_vs_random_walk": ("nominal", 32),
        "coverage_90_raw": ("nominal", 0.90),
        "coverage_68_raw": ("nominal", 0.68),
        "coverage_90_split_sample": ("nominal", 0.90),
        "fevd_global_share_uk_gdp": ("point", 0.40),
        "fevd_global_share_uk_cpi": ("point", 0.50),
        "fevd_domestic_share_uk_gdp": ("point", 0.40),
        "fevd_domestic_share_uk_cpi": ("point", 0.40),
    }


def test_per_origin_scores_reproduce_every_committed_coverage_cell():
    by_origin = _load("coverage_by_origin.json")
    prod = _load("coverage_evaluation.json")["production_spec"]["coverage"]
    for lv in ("68", "90"):
        share = (np.asarray(by_origin["stretch"][lv]) <= 1).mean(axis=0)
        for h in by_origin["horizons"]:
            for j, var in enumerate(by_origin["variables"]):
                assert share[h - 1, j] == pytest.approx(
                    prod[lv][f"h{h}"][var], abs=1e-4), (lv, h, var)


def test_per_origin_scores_are_not_stale():
    assert _load("coverage_by_origin.json")["code_version"] \
        == _script("run_coverage_by_origin").code_version(), (
            "evaluation code or data changed: run "
            "scripts/run_coverage_by_origin.py")


def test_split_sample_factor_uses_only_observed_outturns(mod):
    """Changing the scores of origin i must not change the split-sample
    result at any earlier origin, nor at horizons whose outturn from i was
    not yet known."""
    by_origin = _load("coverage_by_origin.json")
    base = mod.inside_arrays(by_origin)["split90"]
    i = 25
    moved = json.loads(json.dumps(by_origin))
    moved["stretch"]["90"][i] = [[99.0] * 8 for _ in range(8)]
    new = mod.inside_arrays(moved)["split90"]
    for h in range(8):
        # the (h+1)-quarter outturn of origin i is seen at origin i + h + 1
        known = i + h + 1
        keep = [o for o in range(known) if o != i]
        np.testing.assert_array_equal(new[keep, h], base[keep, h])


def test_coverage_intervals_keep_blocks_of_origins_together(mod, checks):
    """Blocks must be longer than the forecast window, and the interval must
    be wider than one that treats origins as independent."""
    by_origin = _load("coverage_by_origin.json")
    assert mod.BLOCK > max(by_origin["horizons"])
    inside = mod.inside_arrays(by_origin)
    for id_, key in (("coverage_90_raw", "raw90"),
                     ("coverage_68_raw", "raw68"),
                     ("coverage_90_split_sample", "split90")):
        lo, hi = checks[id_]["interval"]
        assert [lo, hi] == mod.coverage_interval(inside[key])
        assert lo < checks[id_]["value"] < hi
        ilo, ihi = mod.coverage_interval(inside[key], block=1)
        assert hi - lo > 1.5 * (ihi - ilo)


def test_intervals_match_the_band_decision_note(checks):
    """docs/band_decision.md quotes the same three intervals."""
    note = (REPO / "docs" / "band_decision.md").read_text(encoding="utf-8")
    for id_, label in (("coverage_90_raw", "Raw 90% coverage, all origins"),
                       ("coverage_68_raw", "Raw 68% coverage, all origins"),
                       ("coverage_90_split_sample",
                        "Gaussian k, rolling origin")):
        line = next(x for x in note.splitlines() if x.startswith(f"| {label}"))
        lo, hi = map(float, re.search(r"([\d.]+)–([\d.]+) \|$", line).groups())
        got = checks[id_]["interval"]
        assert got[0] == pytest.approx(lo, abs=0.006)
        assert got[1] == pytest.approx(hi, abs=0.006)


def test_band_factor_is_the_mean_of_the_committed_factors(checks):
    block = _load("coverage_evaluation.json")["band_scale_factors"][
        "production_spec"]["90"]
    values = [v for h in block.values() for v in h.values()]
    assert len(values) == 64 and None not in values
    assert checks["band_factor_full_sample"]["value"] == pytest.approx(
        np.mean(values), abs=1e-4)


def test_fevd_shares_are_the_committed_posterior_means(mod, checks):
    """The group mean must equal the sum of the three per-shock means in the
    detailed table: means add up, medians do not."""
    summary = (RESULTS / "summary.md").read_text(encoding="utf-8")
    header = next(x for x in summary.splitlines()
                  if x.startswith("| Variable | World demand"))
    names = [x.strip() for x in header.split("|")[2:-1]]
    world = ("World demand", "World energy", "World supply")
    uk = ("UK demand", "UK supply", "UK mon. pol.")
    for id_, label, shocks in (
            ("fevd_global_share_uk_gdp", "| UK GDP | ", world),
            ("fevd_global_share_uk_cpi", "| UK CPISA | ", world),
            ("fevd_domestic_share_uk_gdp", "| UK GDP | ", uk),
            ("fevd_domestic_share_uk_cpi", "| UK CPISA | ", uk)):
        line = [x for x in summary.splitlines() if x.startswith(label)][-1]
        cells = dict(zip(names, map(float, line.split("|")[2:-1])))
        total = sum(cells[n] for n in shocks)
        assert checks[id_]["value"] == pytest.approx(total / 100, abs=0.0016)
        lo, hi = checks[id_]["interval"]
        assert lo < checks[id_]["value"] < hi


def test_all_impact_restrictions_hold(mod, checks):
    assert mod.restrictions_met(_load("irf_reference.json")) == (33, 33)
    assert checks["sign_zero_restrictions"]["value"] == 1.0


def test_check_mode_fails_on_a_stale_file(mod, monkeypatch, tmp_path):
    stale = tmp_path / "evaluation.json"
    stale.write_text("{}\n")
    monkeypatch.setattr(mod, "OUT", str(stale))
    monkeypatch.setattr(sys, "argv", ["build_evaluation.py", "--check"])
    with pytest.raises(SystemExit, match="stale"):
        mod.main()


def test_summary_prose_quotes_its_own_table(mod):
    """The benchmark paragraph used to say the UK CPI share fell short of the
    paper's 50% after the table had moved to 52%."""
    summary = (RESULTS / "summary.md").read_text(encoding="utf-8")
    gdp = mod.group_share(summary, "UK GDP")["mean"]
    cpi = mod.group_share(summary, "UK CPI")["mean"]
    assert (f"the global share here is {gdp:.1%} of UK GDP and {cpi:.1%} of "
            "UK CPI") in summary
    assert "falls materially short" not in summary
