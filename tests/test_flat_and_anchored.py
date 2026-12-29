"""Flat sterling and oil with the 2% CPI anchor (docs/flat_and_anchored.md)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from boe_var.data import COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CPI = COLUMNS.index("cpisa")


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(ROOT / "scripts"))
    path = ROOT / "scripts" / "run_flat_and_anchored_evaluation.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def committed():
    return json.loads((ROOT / "results" / "flat_and_anchored.json").read_text())


def _scores(both, flat=0.95, anchor=0.95, periods=(1.0, 1.0)):
    """err and crps for four origins, two per period, with constant ratios."""
    origins = ["2019Q3", "2019Q4", "2020Q1", "2020Q2"]
    base = np.ones((4, 8, len(COLUMNS)))
    scale = np.array([periods[0]] * 2 + [periods[1]] * 2)[:, None, None]
    crps = {"published": base, "flat": base * flat, "anchor": base * anchor,
            "both": base * both * scale}
    return {k: v.copy() for k, v in crps.items()}, crps, origins


def test_rule_needs_every_condition(script):
    assert script.rule(*_scores(0.9))["met"]
    # Worse than one of the parts.
    assert not script.rule(*_scores(0.96))["met"]
    # Better on average, worse in one period.
    out = script.rule(*_scores(0.9, periods=(0.8, 1.15)))
    assert not out["1_better_in_both_periods"] and not out["met"]


def test_one_headline_cell_over_the_limit_fails_the_rule(script):
    err, crps, origins = _scores(0.9)
    crps["both"][:, 1, CPI] = 1.021
    out = script.rule(err, crps, origins)
    assert out["all_origins"]["worst_cell"] == "crps_cpisa_h2"
    assert not out["met"]
    # Sterling is reported but not in the rule.
    err, crps, origins = _scores(0.9)
    crps["both"][:, 1, COLUMNS.index("eri")] = 2.0
    assert script.rule(err, crps, origins)["met"]


def test_committed_result_is_not_stale(committed):
    from boe_var.evaluation import evaluation_code_version

    assert committed["code_version"] == evaluation_code_version(extra_paths=(
        ROOT / "scripts" / "run_flat_and_anchored_evaluation.py",
        ROOT / "src" / "boe_var" / "conditional.py",
        ROOT / "src" / "boe_var" / "long_run_anchor.py",
        ROOT / "scripts" / "run_long_run_anchor_evaluation.py",
        ROOT / "scripts" / "run_coverage_evaluation.py"))


def test_single_changes_match_their_own_evaluations(committed):
    """'anchor' and 'flat' here are the forecasts scored on their own before."""
    alone = json.loads((ROOT / "results" / "long_run_anchor.json").read_text())
    for v in COLUMNS:
        np.testing.assert_allclose(
            committed["specs"]["anchor"]["vs_published"]["crps_ratio"][v],
            alone["specs"]["anchor_12q"]["vs_published"]["crps_ratio"][v][:8],
            atol=2e-4)
        # The 8-quarter evaluation holds the paths for 8 quarters, not 12.
        flat = json.loads((ROOT / "results" / "flat_path_evaluation.json").read_text())
        np.testing.assert_allclose(
            committed["specs"]["flat"]["vs_published"]["rmse_ratio"][v],
            flat["candidates"]["flat_eri_oil"]["relative_rmse_vs_unconditional"][v],
            atol=0.02)
    assert committed["current_forecast"]["published"] == \
        alone["current_forecast"]["published"]
    assert committed["current_forecast"]["anchor"] == \
        alone["current_forecast"]["anchor_12q"]


def test_flat_paths_are_flat_at_one_origin(script):
    """One origin runs end to end, and no-change is the sterling forecast."""
    row = script.one_origin(3)
    y = script.load_data().to_numpy(float)
    o = script.FIRST_ORIGIN + 3
    j = COLUMNS.index("eri")
    np.testing.assert_allclose(row["err"]["flat"][:, j],
                               y[o, j] - y[o + 1: o + 9, j], atol=1e-6)


def test_gain_without_the_variables_that_improve_by_construction(committed):
    def mean(name, leave_out):
        cells = committed["specs"][name]["vs_drift"]["rmse_ratio"]
        return np.exp(np.mean([np.log(v) for k, v in cells.items()
                               if k not in leave_out]))

    flat = ("eri", "oil_price")
    assert mean("published", flat) == pytest.approx(0.964, abs=5e-4)
    assert mean("both", flat) == pytest.approx(0.923, abs=5e-4)
    assert mean("published", (*flat, "bank_rate")) == pytest.approx(0.965, abs=5e-4)
    assert mean("both", (*flat, "bank_rate")) == pytest.approx(0.956, abs=5e-4)


def test_recorded_findings(committed):
    rule = committed["rule"]
    assert not rule["met"]
    assert rule["1_better_in_both_periods"]
    assert rule["all_origins"]["3_better_than_either_part"]
    assert rule["all_origins"]["worst_cell"] == "crps_cpisa_h2"
    assert 1.02 < rule["all_origins"]["worst_ratio"] < 1.025
    assert committed["specs"]["both"]["vs_drift"]["significantly_below_of_64"] == 0
