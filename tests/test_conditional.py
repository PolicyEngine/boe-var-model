"""Opt-in forecasts centred on flat sterling and oil paths."""

import json
from pathlib import Path

import numpy as np
import pytest

from boe_var.bvar import PosteriorDraw
from boe_var.conditional import flat_path_forecast, flat_path_shift
from boe_var.forecast import unconditional_forecast

ROOT = Path(__file__).resolve().parents[1]


def _draw(cross=0.5):
    # y1 follows its own lag; y0 is a random walk. Constant 0.1 on y1.
    Pi = np.array([[1.0, 0.0, 0.0], [0.2, 0.5, 0.1]])
    return PosteriorDraw(Pi=Pi, Sigma=np.array([[1.0, cross], [cross, 2.0]]),
                         lags=1, k=2)


def test_chosen_variable_is_flat_and_empty_choice_changes_nothing():
    y = np.array([[0.0, 0.0], [1.0, 3.0]])
    f = flat_path_forecast(_draw(), y, [1], horizons=6)
    np.testing.assert_allclose(f[:, 1], 3.0, atol=1e-10)
    np.testing.assert_array_equal(flat_path_shift(_draw(), y, [], 6), 0.0)


def test_one_step_shift_is_the_regression_on_the_conditioned_error():
    """E[u0 | u1] = Sigma01 / Sigma11 * u1, worked by hand."""
    y = np.array([[0.0, 0.0], [1.0, 3.0]])
    base = unconditional_forecast(_draw(), y, horizons=1)[0]
    shift = flat_path_shift(_draw(), y, [1], 1)[0]
    assert shift[1] == pytest.approx(3.0 - base[1])
    assert shift[0] == pytest.approx(0.5 / 2.0 * shift[1])


def test_bad_columns_are_refused():
    y = np.array([[0.0, 0.0], [1.0, 3.0]])
    with pytest.raises(ValueError):
        flat_path_shift(_draw(), y, [2], 3)
    with pytest.raises(ValueError):
        flat_path_shift(_draw(), y, [1, 1], 3)


def test_committed_evidence_covers_every_candidate_tried():
    d = json.loads((ROOT / "results" / "flat_path_evaluation.json").read_text())
    assert {"unconditional", "flat_eri", "flat_eri_oil",
            "flat_eri_oil_rate"} <= set(d["candidates"])
    assert d["origins"] == 50
    # conditioning on a flat path makes the point forecast equal to no change
    rel = d["candidates"]["flat_eri_oil"]["relative_rmse_vs_random_walk"]
    np.testing.assert_allclose(rel["eri"], 1.0, atol=1e-9)
    np.testing.assert_allclose(rel["oil_price"], 1.0, atol=1e-9)


def test_the_comparison_is_with_the_published_forecast():
    """Same prior as rolling_evaluation.json's production_spec, so same errors."""
    flat = json.loads((ROOT / "results" / "flat_path_evaluation.json").read_text())
    rolling = json.loads((ROOT / "results" / "rolling_evaluation.json").read_text())
    base = flat["candidates"]["unconditional"]
    for h, row in enumerate(rolling["production_spec"]["horizons"]):
        for var, value in row["relative_rmse_vs_drift_by_variable"].items():
            assert base["relative_rmse_vs_drift"][var][h] == pytest.approx(
                value, abs=1e-4), (h + 1, var)
    assert base["below_drift_of_64"] == 35
