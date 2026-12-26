"""Forecasts centred on flat paths for chosen variables (opt-in).

The unconditional forecast lets the VAR predict sterling and the oil price.
Its past errors on both are larger than those of a no-change forecast at most
horizons. Here the *centre* of the forecast holds those variables at their
last value, and every other variable moves as the estimated error covariance
implies: the smallest set of reduced-form shocks that delivers the path
(Doan, Litterman and Sims 1984; Waggoner and Zha 1999).

Only the centre moves. The spread of each draw's paths is kept, so sterling
and oil stay uncertain; this is not a scenario in which they are known.
Published forecasts do not use this module.
"""

from __future__ import annotations

import numpy as np

from .analysis import _ma_coeffs
from .forecast import shock_factor, unconditional_forecast

__all__ = ["FLAT_VARIABLES", "flat_path_shift", "flat_path_forecast"]

FLAT_VARIABLES = ("eri", "oil_price")


def flat_path_shift(draw, y_hist, flat_index, horizons: int = 13) -> np.ndarray:
    """(horizons, k) change in the forecast's centre for one posterior draw.

    Add it to ``unconditional_forecast`` or to any path from
    ``sample_forecast`` for the same draw. ``flat_index``: columns held at
    their last observed value.
    """
    flat = [int(i) for i in flat_index]
    k = draw.k
    if len(set(flat)) != len(flat) or any(not 0 <= i < k for i in flat):
        raise ValueError("flat_index must be distinct columns of y_hist")
    if not flat:
        return np.zeros((horizons, k))
    y_hist = np.asarray(y_hist, dtype=float)
    base = unconditional_forecast(draw, y_hist, horizons=horizons)
    psi = _ma_coeffs(draw, shock_factor(draw.Sigma), horizons)
    M = np.zeros((horizons * k, horizons * k))
    for h in range(horizons):
        for s in range(h + 1):
            M[h * k:(h + 1) * k, s * k:(s + 1) * k] = psi[h - s]
    rows = np.array([h * k + i for h in range(horizons) for i in flat])
    gap = np.tile(y_hist[-1, flat], horizons) - base.ravel()[rows]
    R = M[rows]
    shocks = R.T @ np.linalg.solve(R @ R.T, gap)
    return (M @ shocks).reshape(horizons, k)


def flat_path_forecast(draw, y_hist, flat_index, horizons: int = 13) -> np.ndarray:
    """Point forecast with the chosen variables held at their last value."""
    return (unconditional_forecast(draw, y_hist, horizons=horizons)
            + flat_path_shift(draw, y_hist, flat_index, horizons))
