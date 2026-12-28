"""Forecasts with UK CPI inflation anchored at the 2% target (opt-in).

The published model has no inflation anchor, so its CPI forecast carries recent
inflation forward. Here the simulated forecast paths are reweighted so that mean
four-quarter CPI inflation at a chosen horizon equals the target. Of all such
weights these are the closest to the original ones in Kullback-Leibler
divergence (entropic tilting; Robertson, Tallman and Whiteman 2005).

The estimated model does not change: this adjusts a forecast, not the
coefficients, impulse responses or variance shares. Published forecasts do not
use this module. Plan, rule and results: ``docs/long_run_anchor.md``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import aggregate
from .data import COLUMNS
from .forecast import forecast_bands, sample_forecast

__all__ = ["CPI_TARGET_PCT", "ANCHOR_HORIZON", "check_target_known",
           "tilt_weights", "anchor_weights", "anchored_forecast_bands"]

# The 2% CPI target was set on 10 December 2003.
CPI_TARGET_PCT = 2.0
TARGET_KNOWN_FROM = pd.Period("2003Q4", "Q")
ANCHOR_HORIZON = 12
I_CPI = COLUMNS.index("cpisa")


def check_target_known(origin) -> None:
    """Refuse a forecast origin at which the 2% CPI target did not yet exist."""
    if pd.Period(origin, "Q") < TARGET_KNOWN_FROM:
        raise ValueError(f"the 2% CPI target was not known at {origin}; "
                         f"it dates from {TARGET_KNOWN_FROM}")


def tilt_weights(values, target: float, base_weights=None) -> np.ndarray:
    """Weights summing to 1 with ``weights @ values == target``.

    w_i is proportional to base_i * exp(gamma * values_i), the minimum
    Kullback-Leibler change from ``base_weights`` (equal weights if None).
    Raises if ``target`` lies outside the range of the values.
    """
    g = np.asarray(values, dtype=float)
    base = np.ones(len(g)) if base_weights is None else \
        np.asarray(base_weights, dtype=float)
    base = base / base.sum()
    x = g - target
    live = x[base > 0]
    if not live.min() < 0 < live.max():
        raise ValueError("target is outside the range of the simulated paths")
    scale = np.sqrt(base @ (x - base @ x) ** 2)
    x = x / scale

    def weights(gamma):
        e = gamma * x
        w = base * np.exp(e - e[base > 0].max())
        return w / w.sum()

    # The tilted mean rises with gamma, so bracket the root and bisect.
    lo, hi = -1.0, 1.0
    while weights(lo) @ x > 0:
        lo *= 2.0
    while weights(hi) @ x < 0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if weights(mid) @ x > 0:
            hi = mid
        else:
            lo = mid
    return weights(0.5 * (lo + hi))


def anchor_weights(paths, y_hist, horizon: int = ANCHOR_HORIZON,
                   base_weights=None) -> np.ndarray:
    """Path weights that put mean CPI inflation ``horizon`` quarters out at 2%.

    ``paths``: (n, H, k) simulated levels with H >= ``horizon``.
    """
    paths = np.asarray(paths, dtype=float)
    if not 1 <= horizon <= paths.shape[1]:
        raise ValueError("the paths do not reach the anchor horizon")
    cpi = paths[:, :, I_CPI]
    year_ago = (cpi[:, horizon - 5] if horizon > 4
                else np.asarray(y_hist, dtype=float)[horizon - 5, I_CPI])
    # The four-quarter rate is 100 * log difference, so convert the 2%.
    return tilt_weights(cpi[:, horizon - 1] - year_ago,
                        100.0 * np.log1p(CPI_TARGET_PCT / 100.0), base_weights)


def anchored_forecast_bands(pairs_or_draws, y_hist, horizons: int = 13,
                            weights=None, n_paths: int = 5, rng=None,
                            anchor: bool = False, origin=None,
                            anchor_horizon: int = ANCHOR_HORIZON) -> dict:
    """``forecast.forecast_bands`` with an opt-in CPI anchor.

    With ``anchor=False`` (the default) this is ``forecast_bands``, bit for bit.
    With ``anchor=True`` the same paths are reweighted; ``origin`` (the last
    quarter of ``y_hist``) is then required, to check the target was known.
    """
    if not anchor:
        return forecast_bands(pairs_or_draws, y_hist, horizons=horizons,
                              weights=weights, n_paths=n_paths, rng=rng)
    if origin is None:
        raise ValueError("origin is required with anchor=True")
    check_target_known(origin)
    rng = np.random.default_rng() if rng is None else rng
    paths, w = [], []
    for i, item in enumerate(pairs_or_draws):
        draw = item[0] if isinstance(item, (tuple, list)) else item
        for _ in range(n_paths):
            paths.append(sample_forecast(draw, y_hist, horizons=horizons,
                                         rng=rng))
            w.append(1.0 if weights is None else float(weights[i]))
    return aggregate(paths, weights=anchor_weights(
        np.asarray(paths), y_hist, anchor_horizon, w))
