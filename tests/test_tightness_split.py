"""results/tightness_split.json is current and says what its page says."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_tightness_split as split  # noqa: E402


@pytest.fixture(scope="module")
def fresh():
    return json.loads(json.dumps(split.compute()))


def test_the_committed_file_is_current(fresh):
    assert split.close(json.loads(split.OUT.read_text()), fresh)
    assert split.OUT.with_suffix(".md").read_text() == split.render(fresh)


def test_the_closed_form_matches_the_rolling_evaluation(fresh):
    """The same forecasts as the simulated evaluation, up to its noise."""
    rolling = json.loads((ROOT / "results" / "rolling_evaluation.json").read_text())
    simulated = rolling["production_spec"]["horizons"][0]["bvar_rmse_by_variable"]
    for name, value in fresh["published_rmse_one_quarter"].items():
        assert value == pytest.approx(simulated[name], rel=0.02), name


def test_the_finding(fresh):
    """Tighter is better on average but worse for UK CPI, on unseen origins."""
    assert fresh["chosen_on_first_half"] == 0.05
    held_out = fresh["rows"]["0.05"]["last"]
    assert 0.95 < held_out["all"] < 1.0
    assert held_out["cpisa"] > 1.1
