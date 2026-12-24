"""Cross-verification of the ARRW (2018) zero-restriction importance weight.

The weight's volume element is computed in ``identification.py`` through the
null space of the numerical Jacobian of the zero-restriction map (the
bsvarSIGNs route, with a smooth null-space basis). These tests verify it
end-to-end against an INDEPENDENT construction that never touches that
machinery: because the impact matrix satisfies B = chol(Sigma) @ Q, the zero
restrictions are literal zero ENTRIES of B, so the restricted manifold can be
parameterized explicitly by the free entries of B (plus Aplus), giving a
second, independent orthonormal tangent basis and volume element.

A further test documents why we deliberately deviate from bsvarSIGNs'
numerics: its C++ g_fh builds null-space bases with Armadillo's SVD-based
null(), which is discontinuous under the finite-difference steps used to
compute the Jacobian (measured jumps of order 1e6 * h), so its volume
element is dominated by basis-jump noise. Our _null_smooth basis is locally
smooth by construction; the test asserts our g.f map is finite-difference
continuous.
"""

from __future__ import annotations

import numpy as np
import pytest

from boe_var import identification as ident
from boe_var.identification import (
    K,
    SHOCKS,
    ZERO_RESTRICTIONS,
    _g_fh,
    _num_jacobian,
    draw_Q,
    log_importance_weight,
)

FREE_ENTRIES = [
    (v, j)
    for j in range(K)
    for v in range(K)
    if v not in ZERO_RESTRICTIONS[SHOCKS[j]]
]


def _independent_log_weight(B_coef: np.ndarray, Sigma: np.ndarray,
                            Q: np.ndarray) -> float:
    """ARRW log weight via explicit parameterization of the zero manifold.

    The manifold {x = [vec(A0); vec(Aplus)] : impact zeros hold} is the
    image of psi(theta) with theta = (free entries of B = chol(Sigma) Q,
    entries of Aplus): A0 = inv(B'), Aplus free. The volume element is
    computed on the orthonormalized columns of D(psi) -- no Dz, no null
    spaces. Volume elements are invariant to the orthonormal tangent basis,
    so this must agree with the package's null(Dz) construction exactly.
    """
    m = B_coef.shape[0]
    n_free = len(FREE_ENTRIES)

    def psi(theta):
        B = np.zeros((K, K))
        for t, (v, j) in zip(theta[:n_free], FREE_ENTRIES):
            B[v, j] = t
        A0 = np.linalg.inv(B.T)
        # x = [vec(A0); vec(Aplus)]; the Aplus coordinates are free and
        # pass through unchanged.
        return np.concatenate([A0.reshape(-1, order="F"),
                               theta[n_free:]])

    L = np.linalg.cholesky(Sigma)
    B = L @ Q
    A0 = np.linalg.solve(L.T, Q)
    Aplus = B_coef @ A0
    theta0 = np.concatenate([
        np.array([B[v, j] for v, j in FREE_ENTRIES]),
        Aplus.reshape(-1, order="F"),
    ])
    x = np.concatenate([A0.reshape(-1, order="F"),
                        Aplus.reshape(-1, order="F")])
    assert np.allclose(psi(theta0), x, atol=1e-9)

    Dpsi = _num_jacobian(psi, theta0)
    U, _ = np.linalg.qr(Dpsi)                    # orthonormal tangent basis
    Dgf = _num_jacobian(lambda v: _g_fh(v, K, m), x)
    DN = Dgf @ U
    # slogdet computes the raw determinant internally for the sign, which
    # under/overflows on this well-conditioned but large Gram matrix and
    # emits spurious warnings; the log-determinant it returns is correct.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        _, ld = np.linalg.slogdet(DN.T @ DN)
        _, ldA0 = np.linalg.slogdet(A0)
    return float(-(2 * K + m + 1) * ldA0 - 0.5 * ld)


def _random_case(rng, m=0):
    A = rng.standard_normal((K, K + 4))
    Sigma = A @ A.T / (K + 4)
    B_coef = 0.1 * rng.standard_normal((m, K))
    Q = draw_Q(Sigma, rng)
    return B_coef, Sigma, Q


@pytest.mark.parametrize("m", [0, 2])
def test_weight_matches_independent_parameterization(m):
    """Null-space route == explicit-parameterization route, full 8-var set."""
    rng = np.random.default_rng(7)
    for _ in range(2):
        B_coef, Sigma, Q = _random_case(rng, m=m)
        lw_pkg = log_importance_weight((B_coef, Sigma), Q)
        lw_ind = _independent_log_weight(B_coef, Sigma, Q)
        assert lw_pkg == pytest.approx(lw_ind, abs=1e-6)


def test_weight_invariant_to_reference_basis():
    """The volume element must not depend on the smooth-basis reference."""
    rng = np.random.default_rng(11)
    B_coef, Sigma, Q = _random_case(rng, m=1)
    lw1 = log_importance_weight((B_coef, Sigma), Q)
    saved = dict(ident._REF_CACHE)
    try:
        ident._REF_CACHE.clear()
        ident._REF_CACHE[K] = np.random.default_rng(999).standard_normal(
            (K, K))
        lw2 = log_importance_weight((B_coef, Sigma), Q)
    finally:
        ident._REF_CACHE.clear()
        ident._REF_CACHE.update(saved)
    assert lw1 == pytest.approx(lw2, abs=1e-6)


def test_g_fh_is_finite_difference_continuous():
    """Our g.f map must be smooth at FD scale (bsvarSIGNs' C++ g_fh is not:
    measured jumps of order 1e6*h from Armadillo's SVD null(), which is why
    its volume element was not usable as a numerical benchmark)."""
    rng = np.random.default_rng(3)
    B_coef, Sigma, Q = _random_case(rng, m=0)
    L = np.linalg.cholesky(Sigma)
    A0 = np.linalg.solve(L.T, Q)
    x = A0.reshape(-1, order="F")
    g0 = _g_fh(x, K, 0)
    h = 1e-6
    for i in [0, 5, 20, 40, 63]:
        xp = x.copy()
        xp[i] += h
        fd = np.abs(_g_fh(xp, K, 0) - g0) / h
        assert fd.max() < 1e3, f"g.f jumps at coordinate {i}: {fd.max():.1e}"


def _bsvarsigns_available() -> bool:
    import shutil
    import subprocess
    if shutil.which("Rscript") is None:
        return False
    try:
        r = subprocess.run(
            ["Rscript", "-e",
             'cat(requireNamespace("bsvarSIGNs", quietly=TRUE))'],
            capture_output=True, text=True, timeout=60)
        return "TRUE" in r.stdout
    except Exception:
        return False


@pytest.mark.skipif(not _bsvarsigns_available(),
                    reason="Rscript with bsvarSIGNs not available")
def test_bsvarsigns_cross_check(tmp_path):
    """Compare against the bsvarSIGNs C++ reference on an identical draw.

    The analytically closed-form piece (log ve_f = -(2n+m+1) log|det A0|)
    must agree exactly. The volume-element piece CANNOT be value-matched:
    bsvarSIGNs' g_fh uses Armadillo's SVD null(), whose basis jumps O(1)
    under the finite-difference steps of its Jacobian, so its volume element
    is dominated by basis-jump noise; the test asserts that measured
    discontinuity (finite differences of order >= 1e3) as the documented
    reason for the deviation. Our smooth-basis volume element is instead
    verified against the independent explicit parameterization above.
    """
    import json
    import subprocess

    from boe_var.identification import _shock_order

    rng = np.random.default_rng(21)
    B_coef, Sigma, Q = _random_case(rng, m=2)
    L = np.linalg.cholesky(Sigma)
    A0 = np.linalg.solve(L.T, Q)
    _, ldA0 = np.linalg.slogdet(A0)
    log_ve_f_py = -(2 * K + B_coef.shape[0] + 1) * ldA0

    order = _shock_order(ZERO_RESTRICTIONS)
    payload = {
        "Sigma": Sigma.tolist(), "B": B_coef.tolist(), "Q": Q.tolist(),
        "order": order,
        "zeros": [ZERO_RESTRICTIONS[SHOCKS[j]] for j in order],
    }
    jf = tmp_path / "case.json"
    jf.write_text(json.dumps(payload))
    rscript = tmp_path / "check.R"
    rscript.write_text(r'''
args <- commandArgs(trailingOnly = TRUE)
library(jsonlite)
d <- fromJSON(args[1], simplifyMatrix = TRUE, simplifyDataFrame = FALSE)
ns <- getNamespace("bsvarSIGNs")
gfh <- get("_bsvarSIGNs_g_fh_vec", envir = ns)
N <- nrow(d$Sigma)
order <- unlist(d$order) + 1
Qp <- d$Q[, order]
U <- chol(d$Sigma)
A0 <- solve(U) %*% Qp
Aplus <- d$B %*% A0
Z <- list()
for (i in seq_along(order)) {
  vars <- d$zeros[[i]]
  if (length(vars) == 0) Z[[i]] <- matrix(0, 0, N)
  else { M <- matrix(0, length(vars), N)
         for (r in seq_along(vars)) M[r, vars[[r]] + 1] <- 1
         Z[[i]] <- M }
}
lvf <- -(2 * N + nrow(d$B) + 1) * determinant(A0)$modulus[1]
x <- c(as.vector(A0), as.vector(Aplus))
g0 <- .Call(gfh, Z, x)
h <- 1e-6
jump <- 0
for (i in c(1, 5, 20, 40)) {
  xp <- x; xp[i] <- xp[i] + h
  jump <- max(jump, max(abs(.Call(gfh, Z, xp) - g0)) / h)
}
cat(sprintf("%.12f %.6e\n", lvf, jump))
''')
    r = subprocess.run(["Rscript", str(rscript), str(jf)],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    lvf_r, jump_r = map(float, r.stdout.split()[-2:])
    # Closed-form piece agrees exactly (sign convention: |det A0|).
    assert log_ve_f_py == pytest.approx(lvf_r, abs=1e-8)
    # Documented discontinuity of the C++ g_fh under FD perturbation.
    assert jump_r > 1e3


def _full_jacobian_log_weight(draw_or_coefs, Q: np.ndarray) -> float:
    """The implementation used until 24 December 2026, unchanged: central
    differences of the whole g.f map, n(n+m) columns one at a time. Kept as
    the reference for the faster one."""
    if isinstance(draw_or_coefs, tuple):
        B_coef, Sigma = draw_or_coefs
        B_coef = np.asarray(B_coef, dtype=float)
    else:
        Sigma = draw_or_coefs.Sigma
        Pi = getattr(draw_or_coefs, "Pi", None)
        B_coef = np.zeros((0, K)) if Pi is None else np.asarray(Pi, float).T
    Sigma = np.asarray(Sigma, dtype=float)
    n = Sigma.shape[0]
    m = B_coef.shape[0]

    L = np.linalg.cholesky(Sigma)
    A0 = np.linalg.solve(L.T, Q)          # inv(chol') @ Q
    Aplus = B_coef @ A0
    x = np.concatenate(
        [A0.reshape(-1, order="F"), Aplus.reshape(-1, order="F")]
    )

    n_zeros = ident._n_zero_restrictions()
    d = x.size                            # n(n+m)
    gf0 = _g_fh(x, n, m)
    # Dimension consistency (Arias et al. 2018): each w_j is a unit vector
    # (one redundant coordinate), so the image manifold has dimension
    # mn + n(n+1)/2 + sum_j (dim(w_j) - 1) which must equal dim(x) - #zeros.
    # D_N is therefore tall (gf0.size x (d - n_zeros)) with full column rank,
    # exactly as in bsvarSIGNs.
    assert gf0.size - n == d - n_zeros, (gf0.size, n, d, n_zeros)

    Dz = _num_jacobian(lambda v: ident._zero_fn(v, n, m), x)
    Dgf = _num_jacobian(lambda v: _g_fh(v, n, m), x)
    Nz = ident._null_qr(Dz, d)
    DN = Dgf @ Nz

    # A rank-deficient D_N gives log det = -inf and hence an INFINITE weight,
    # which would then make `lw - lw.max()` NaN for every draw and silently
    # destroy the whole weighted posterior. slogdet signals this by returning
    # 0/-inf/NaN with a RuntimeWarning rather than raising, so check
    # explicitly; identify() drops such draws.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sign, logdet_A0 = np.linalg.slogdet(A0)
        sign_N, ld = np.linalg.slogdet(DN.T @ DN)
    log_ve_f = -(2 * n + m + 1) * logdet_A0   # log|det A0| (sign dropped)
    log_ve_gf = 0.5 * ld
    out = log_ve_f - log_ve_gf
    if not (np.isfinite(logdet_A0) and np.isfinite(ld) and sign_N > 0
            and np.isfinite(out)):
        raise np.linalg.LinAlgError(
            "degenerate volume element in the Arias et al. (2018) importance "
            "weight (rank-deficient D_N or singular A0)"
        )
    return float(out)


def _posterior(n_draws, seed=20260812):
    import pandas as pd

    from boe_var.bvar import BVAR
    from boe_var.data import load_data

    df = load_data().loc[pd.Period("1992Q1", "Q"):pd.Period("2025Q1", "Q")]
    covid = pd.period_range("2020Q1", "2021Q2", freq="Q")
    dummies = np.array([[float(q == c) for c in covid] for q in df.index])
    return BVAR(df.to_numpy(float), lags=4, dummies=dummies).sample_posterior(
        n_draws, seed=seed)


def test_identify_is_unchanged_by_the_faster_weight(monkeypatch):
    """Same posterior and random stream under both implementations: the same
    draws are accepted, with bit-identical impact matrices, and the generator
    ends in the same state. The weights differ by finite-difference rounding
    only: at most 1.3e-6 over 332 draws, the same size as the weight's
    sensitivity to the step. The old code also differenced the columns for
    the lag coefficients, but the map is linear in those, so they had
    rounding error and no truncation error."""
    posterior = _posterior(250)
    rng_new, rng_old = (np.random.default_rng(5) for _ in range(2))
    new = ident.identify(posterior, rng=rng_new)
    monkeypatch.setattr(ident, "log_importance_weight",
                        _full_jacobian_log_weight)
    old = ident.identify(posterior, rng=rng_old)
    assert len(new) == len(old) >= 10
    assert all(a[0] is b[0] for a, b in zip(new, old))
    for a, b in zip(new, old):
        np.testing.assert_array_equal(a[1], b[1])
    assert rng_new.bit_generator.state == rng_old.bit_generator.state
    np.testing.assert_allclose([a[2] for a in new], [b[2] for b in old],
                               rtol=1e-5)


@pytest.mark.parametrize("m", [0, 3])
def test_batched_map_is_the_unbatched_map(m):
    """The stacked evaluation returns g.f and z of each matrix."""
    rng = np.random.default_rng(2)
    stack = []
    for _ in range(3):
        _, Sigma, Q = _random_case(rng)
        stack.append(np.linalg.solve(np.linalg.cholesky(Sigma).T, Q))
    A0 = np.stack(stack)
    tail = np.zeros(m * K)
    x = [np.concatenate([a.reshape(-1, order="F"), tail]) for a in stack]
    np.testing.assert_allclose(
        ident._sigma_w_batch(A0), [_g_fh(v, K, m)[m * K:] for v in x],
        rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(
        ident._zero_batch(A0), [ident._zero_fn(v, K, m) for v in x],
        atol=1e-11)


def test_weight_does_not_depend_on_the_lag_coefficients():
    """The full-Jacobian weight gives the same value for any coefficients."""
    rng = np.random.default_rng(4)
    B_coef, Sigma, Q = _random_case(rng, m=5)
    full = [_full_jacobian_log_weight((b, Sigma), Q)
            for b in (B_coef, 10 * B_coef, np.zeros((0, K)))]
    assert full == pytest.approx([log_importance_weight((B_coef, Sigma), Q)]
                                 * 3, abs=1e-5)


def test_step_size_moves_the_weight_as_much_as_the_new_code_did(monkeypatch):
    """Halving or doubling the finite-difference step moves the log weight by
    rounding only, the size of the gap between the old and new code."""
    rng = np.random.default_rng(8)
    B_coef, Sigma, Q = _random_case(rng)
    base = log_importance_weight((B_coef, Sigma), Q)
    jac = ident._batch_jacobian
    for h in (5e-7, 2e-6):
        monkeypatch.setattr(ident, "_batch_jacobian",
                            lambda f, A0, h=h: jac(f, A0, h))
        assert log_importance_weight((B_coef, Sigma), Q) == pytest.approx(
            base, abs=1e-5)


def _sigma_with_condition(cond: float, rng) -> np.ndarray:
    U, _ = np.linalg.qr(rng.standard_normal((K, K)))
    S = (U * np.geomspace(1.0, 1.0 / cond, K)) @ U.T
    return 0.5 * (S + S.T)


def test_a_badly_conditioned_sigma_raises():
    rng = np.random.default_rng(12)
    ok, bad = (_sigma_with_condition(c, rng) for c in (5e4, 2e5))
    assert np.isfinite(log_importance_weight(
        (np.zeros((0, K)), ok), draw_Q(ok, rng)))
    Q = draw_Q(bad, rng)
    # The old code returned a finite number here.
    assert np.isfinite(_full_jacobian_log_weight((np.zeros((0, K)), bad), Q))
    with pytest.raises(np.linalg.LinAlgError, match="condition number"):
        log_importance_weight((np.zeros((0, K)), bad), Q)


def test_identify_drops_and_counts_a_badly_conditioned_draw():
    """One accepted draw is given a Sigma just over the limit. It is dropped
    and counted; the others keep their impact matrices."""
    from types import SimpleNamespace

    posterior = [SimpleNamespace(Sigma=d.Sigma) for d in _posterior(120)]
    kept = ident.identify(posterior, rng=np.random.default_rng(5))
    assert ident.identify.last_diagnostics["degenerate_weights"] == 0
    limit = sorted(np.linalg.cond(d.Sigma) for d, _, _ in kept)[-2]
    old = ident.MAX_SIGMA_CONDITION
    try:
        ident.MAX_SIGMA_CONDITION = limit
        fewer = ident.identify(posterior, rng=np.random.default_rng(5))
        assert ident.identify.last_diagnostics["degenerate_weights"] == 1
    finally:
        ident.MAX_SIGMA_CONDITION = old
    assert len(fewer) == len(kept) - 1
    left = {id(d): B for d, B, _ in kept}
    for d, B, _ in fewer:
        np.testing.assert_array_equal(B, left[id(d)])


def test_real_draws_are_far_inside_the_condition_limit():
    cond = [np.linalg.cond(d.Sigma) for d in _posterior(2000)]
    assert max(cond) < ident.MAX_SIGMA_CONDITION / 5


@pytest.mark.parametrize("bad", [(6, 4), "cpi_energy", K, 6.0])
def test_a_restriction_that_is_not_an_impact_zero_is_refused(monkeypatch, bad):
    """(variable, horizon) pairs, names and out-of-range rows are refused."""
    rng = np.random.default_rng(6)
    _, Sigma, Q = _random_case(rng)
    monkeypatch.setitem(ident.ZERO_RESTRICTIONS, "world_supply", [bad])
    with pytest.raises(NotImplementedError, match="impact"):
        log_importance_weight((np.zeros((0, K)), Sigma), Q)
