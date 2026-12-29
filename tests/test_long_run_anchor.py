"""The opt-in 2% CPI anchor (docs/long_run_anchor.md)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from boe_var.analysis import weighted_quantile
from boe_var.bvar import BVAR
from boe_var.data import COLUMNS, load_data
from boe_var.forecast import forecast_bands, sample_forecast
from boe_var.long_run_anchor import (
    anchor_weights,
    anchored_forecast_bands,
    check_target_known,
    tilt_weights,
)

ROOT = Path(__file__).resolve().parents[1]
CPI = COLUMNS.index("cpisa")


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "run_long_run_anchor_evaluation",
        ROOT / "scripts" / "run_long_run_anchor_evaluation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fitted():
    y = load_data().to_numpy(float)[:117]
    return y, BVAR(y, lags=4).sample_posterior(60, seed=3)


def test_two_point_tilt_is_the_hand_solution():
    w = tilt_weights([1.0, 3.0], 1.5)
    np.testing.assert_allclose(w, [0.75, 0.25], atol=1e-12)
    # Base weights are kept when the target is already their mean.
    np.testing.assert_allclose(tilt_weights([1.0, 3.0], 2.5, [1, 3]), [0.25, 0.75])


def test_tilting_a_normal_moves_the_mean_and_keeps_the_spread():
    x = np.random.default_rng(0).normal(3.0, 1.5, 200_000)
    w = tilt_weights(x, 2.0)
    assert w @ x == pytest.approx(2.0, abs=1e-9)
    assert np.sqrt(w @ (x - 2.0) ** 2) == pytest.approx(1.5, rel=0.01)


def test_unreachable_target_is_refused():
    with pytest.raises(ValueError, match="outside the range"):
        tilt_weights([3.0, 4.0], 2.0)


def test_default_is_the_published_forecast_bit_for_bit(fitted):
    y, draws = fitted
    a = forecast_bands(draws, y, rng=np.random.default_rng(5))
    b = anchored_forecast_bands(draws, y, rng=np.random.default_rng(5))
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("horizon", [2, 8, 12])
def test_anchor_puts_mean_inflation_at_two_per_cent(fitted, horizon):
    y, draws = fitted
    rng = np.random.default_rng(5)
    paths = np.array([sample_forecast(d, y, horizons=13, rng=rng)
                      for d in draws for _ in range(5)])
    w = anchor_weights(paths, y, horizon)
    level = np.concatenate([y[-4:, CPI], np.tensordot(w, paths, axes=1)[:, CPI]])
    assert level[3 + horizon] - level[horizon - 1] == pytest.approx(
        100 * np.log(1.02))


def test_anchor_needs_an_origin_after_the_target_was_set(fitted):
    y, draws = fitted
    check_target_known("2003Q4")
    with pytest.raises(ValueError, match="not known"):
        check_target_known("2003Q3")
    with pytest.raises(ValueError, match="origin is required"):
        anchored_forecast_bands(draws, y, anchor=True)


def test_nothing_published_uses_the_anchor():
    users = [p.name for d in ("src/boe_var", "scripts")
             for p in (ROOT / d).glob("*.py")
             if "long_run_anchor" in p.read_text()]
    assert sorted(users) == ["long_run_anchor.py",
                             "run_flat_and_anchored_evaluation.py",
                             "run_long_run_anchor_evaluation.py"]


def test_quantiles_match_the_library(script):
    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(400, 2, 3)), rng.random(400)
    q = script.weighted_quantiles(x, w)
    for i, t in enumerate(script.TAUS):
        np.testing.assert_allclose(q[..., i], weighted_quantile(x, t, w))


def test_simulation_repeats_the_published_random_numbers(script):
    """Second origin, five draws: the same paths as run_coverage's loop."""
    y = load_data().to_numpy(float)
    rng = np.random.default_rng(script.SEED)
    for i in range(2):
        train = y[: 81 + i]
        model = BVAR(train, lags=4)
        want = np.array([sample_forecast(d, train, horizons=8, rng=rng)
                         for d in model.sample_posterior(5, seed=script.SEED + 80 + i)
                         for _ in range(script.N_PATHS)])
    got = script.simulate(model, train, 1, n_draws=5)
    np.testing.assert_allclose(got[:, :8], want, rtol=0, atol=1e-8)


def test_rule_reads_each_condition(script):
    good = np.full((12, 8), 0.99)
    assert script.rule_block(good, good)["holds"]
    short = good.copy()
    short[2, COLUMNS.index("uk_gdp")] = 1.021
    assert not script.rule_block(short, good)["holds"]
    assert not script.rule_block(good, short)["holds"]
    long = good.copy()
    long[7, CPI] = 1.001
    assert not script.rule_block(good, long)["holds"]
    other = good.copy()
    other[:, COLUMNS.index("bank_rate")] = 2.0      # reported, not in the rule
    assert script.rule_block(other, other)["holds"]


@pytest.fixture(scope="module")
def committed():
    return json.loads((ROOT / "results" / "long_run_anchor.json").read_text())


def test_committed_result_is_not_stale(committed, script):
    from boe_var.evaluation import evaluation_code_version

    assert committed["code_version"] == evaluation_code_version(extra_paths=(
        ROOT / "scripts" / "run_long_run_anchor_evaluation.py",
        ROOT / "src" / "boe_var" / "long_run_anchor.py",
        ROOT / "scripts" / "run_coverage_evaluation.py"))


def test_committed_result_regenerates_at_one_origin(committed, script):
    row = script.one_origin(3)
    for name in script.SPECS:
        saved = committed["uk_cpi_by_origin"][name]
        np.testing.assert_allclose(row["err"][name][:, CPI], saved["error"][3],
                                   atol=2e-3)
        np.testing.assert_allclose(row["crps"][name][:, CPI], saved["crps"][3],
                                   atol=2e-3)


def test_recorded_findings(committed):
    """The rule is met, nothing is significant, and the gain is pre-2020."""
    a = committed["specs"]["anchor_12q"]
    assert committed["rule_met"]
    assert a["rule_all_origins"]["crps_cpisa_h8"] == pytest.approx(0.958, abs=2e-3)
    assert a["vs_published"]["significantly_better_crps_of_64"] == 0
    assert a["vs_drift"]["significantly_below_of_64"] == 0
    split = a["uk_cpi_crps_ratio_by_period"]
    assert split["origins_to_2019Q4"][7] < 0.9
    assert split["origins_from_2020Q1"][7] > 0.99
