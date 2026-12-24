"""Zero + sign restriction identification (Arias, Rubio-Ramirez & Waggoner, 2018).

Encodes Table 2 of Brignone & Piffer (2025), impact restrictions only, and
implements the ARRW recursive construction of orthogonal Q such that
B = chol(Sigma) @ Q satisfies the zero restrictions exactly; sign
restrictions are imposed by accept/reject.
"""

from __future__ import annotations

import numpy as np

# Variable order (rows of B)
VARIABLES = [
    "world_gdp",
    "world_cpi",
    "oil_price",
    "bank_rate",
    "eri",
    "cpisa",
    "cpi_energy",
    "uk_gdp",
]

# Shock order (columns of B)
SHOCKS = [
    "world_demand",
    "world_energy",
    "world_supply",
    "unident_global",
    "uk_demand",
    "uk_supply",
    "uk_monpol",
    "unident_uk",
]

K = len(VARIABLES)

# Zero restrictions on impact: shock -> variable indices with zero response.
# UK shocks (incl. unident_uk) have zero impact on the world block
# (world_gdp, world_cpi, oil_price); world_supply has zero impact on
# cpi_energy; unident_global carries no restrictions at all.
ZERO_RESTRICTIONS: dict[str, list[int]] = {
    "world_demand": [],
    "world_energy": [],
    "world_supply": [6],          # cpi_energy
    "unident_global": [],
    "uk_demand": [0, 1, 2],       # world_gdp, world_cpi, oil_price
    "uk_supply": [0, 1, 2],
    "uk_monpol": [0, 1, 2],
    "unident_uk": [0, 1, 2],
}

# Sign restrictions on impact: shock -> list of (variable_index, sign).
SIGN_RESTRICTIONS: dict[str, list[tuple[int, int]]] = {
    "world_demand": [(0, +1), (1, +1), (5, +1), (6, +1), (7, +1)],
    "world_energy": [(0, +1), (1, -1), (2, -1), (5, -1), (6, -1), (7, +1)],
    "world_supply": [(0, +1), (1, -1), (5, -1), (7, +1)],
    "unident_global": [],
    "uk_demand": [(3, +1), (5, +1), (7, +1)],
    "uk_supply": [(5, -1), (7, +1)],
    "uk_monpol": [(3, +1), (5, -1), (7, -1)],
    "unident_uk": [],
}


def _shock_order(zero_restrictions: dict[str, list[int]]) -> list[int]:
    """Shock (column) indices ordered by number of zero restrictions, most first.

    Ties broken by original position for determinism. The ARRW recursive
    algorithm requires processing columns with more zero restrictions first.
    """
    return sorted(range(K), key=lambda j: (-len(zero_restrictions[SHOCKS[j]]), j))


def draw_Q(
    Sigma: np.ndarray,
    rng: np.random.Generator | None = None,
    zero_restrictions: dict[str, list[int]] | None = None,
) -> np.ndarray:
    """Draw orthogonal Q such that B = chol(Sigma) @ Q satisfies the zero restrictions.

    For column q_j of Q, the zero restriction B[v, j] = 0 reads
    L[v, :] @ q_j = 0 where L = chol(Sigma). Following Arias et al. (2018),
    columns are drawn recursively (most-restricted first): draw z ~ N(0, I),
    project onto the null space of the matrix stacking the relevant rows of L
    and the previously drawn columns, then normalize.
    """
    if rng is None:
        rng = np.random.default_rng()
    if zero_restrictions is None:
        zero_restrictions = ZERO_RESTRICTIONS

    L = np.linalg.cholesky(np.asarray(Sigma, dtype=float))
    order = _shock_order(zero_restrictions)

    Q = np.zeros((K, K))
    drawn: list[np.ndarray] = []
    for j in order:
        rows = zero_restrictions[SHOCKS[j]]
        constraints = [L[v, :] for v in rows] + drawn
        z = rng.standard_normal(K)
        if constraints:
            M = np.vstack(constraints)
            # Project z onto the null space of M.
            # Use SVD-based null-space basis for numerical robustness.
            _, s, Vt = np.linalg.svd(M)
            rank = int(np.sum(s > 1e-12 * s[0])) if s.size else 0
            N = Vt[rank:].T  # K x (K - rank), orthonormal null-space basis
            if N.shape[1] == 0:
                raise ValueError(
                    f"No feasible direction for shock '{SHOCKS[j]}': "
                    "too many zero restrictions."
                )
            z = N @ (N.T @ z)
        nrm = np.linalg.norm(z)
        if nrm < 1e-12:  # pragma: no cover - probability zero
            raise RuntimeError("Degenerate draw; retry.")
        q = z / nrm
        Q[:, j] = q
        drawn.append(q)
    return Q


def check_signs(
    B: np.ndarray,
    sign_restrictions: dict[str, list[tuple[int, int]]] | None = None,
) -> np.ndarray | None:
    """Check sign restrictions on impact matrix B, allowing column sign flips.

    For each shock column with sign restrictions, accept if all restrictions
    hold either for the column as drawn or for its negation (standard
    normalization); the flipped column is used in the returned matrix.
    Returns the (possibly flipped) B if all columns pass, else None.
    """
    if sign_restrictions is None:
        sign_restrictions = SIGN_RESTRICTIONS
    B = np.asarray(B, dtype=float).copy()
    for j, shock in enumerate(SHOCKS):
        restr = sign_restrictions.get(shock, [])
        if not restr:
            continue
        col = B[:, j]
        if all(s * col[v] > 0 for v, s in restr):
            continue
        if all(s * (-col[v]) > 0 for v, s in restr):
            B[:, j] = -col
            continue
        return None
    return B


def draw_B(
    Sigma: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """One candidate B = chol(Sigma) @ draw_Q(...); None if signs rejected."""
    Q = draw_Q(Sigma, rng)
    B = np.linalg.cholesky(np.asarray(Sigma, dtype=float)) @ Q
    return check_signs(B)


# ---------------------------------------------------------------------------
# Chan-Matthes-Yu (2025) blockwise permutation search (arXiv 2503.20668,
# Algorithm 1 + Proposition 1, adapted to zero restrictions).
#
# The Haar measure is invariant under column permutations and sign flips, but
# with zero restrictions a column may only be relabelled to a shock position
# with the IDENTICAL zero-restriction set. Blocks of exchangeable shocks:
#   - {world_demand, world_energy, unident_global}: no zeros
#   - {world_supply}: singleton (zero on cpi_energy)
#   - {uk_demand, uk_supply, uk_monpol, unident_uk}: zeros on vars 0, 1, 2
# ---------------------------------------------------------------------------

BLOCKS: list[list[int]] = [[0, 1, 3], [2], [4, 5, 6, 7]]

_WILDCARD = 2  # T-matrix marker: unrestricted shock accepts any column, any sign


def _block_T(B: np.ndarray, block: list[int], sign_restrictions) -> np.ndarray:
    """T[j, i] over a block: +1 if column block[i] satisfies shock block[j]'s
    sign restrictions as-is, -1 if the negated column does, _WILDCARD if the
    shock is unrestricted (accepts anything), 0 otherwise."""
    nb = len(block)
    T = np.zeros((nb, nb), dtype=int)
    for a, j in enumerate(block):
        restr = sign_restrictions.get(SHOCKS[j], [])
        for b, i in enumerate(block):
            col = B[:, i]
            if not restr:
                T[a, b] = _WILDCARD
            elif all(s * col[v] > 0 for v, s in restr):
                T[a, b] = +1
            elif all(s * col[v] < 0 for v, s in restr):
                T[a, b] = -1
    return T


def _valid_matchings(T: np.ndarray) -> list[tuple[int, ...]]:
    """All assignments of block columns to shocks with no zero T-entry."""
    from itertools import permutations

    nb = T.shape[0]
    return [p for p in permutations(range(nb))
            if all(T[a, p[a]] != 0 for a in range(nb))]


def count_relabellings(
    B: np.ndarray,
    sign_restrictions: dict[str, list[tuple[int, int]]] | None = None,
) -> int:
    """Number of within-block relabellings of B that satisfy the signs.

    :func:`permutation_search` keeps ONE of these at random, so a rotation
    whose orbit holds n valid relabellings is proposed 1/n times as often as
    each of them would be by plain accept/reject under the uniform (Haar)
    prior. Its importance weight must therefore be multiplied by n;
    :func:`identify` does that. n is the same for every member of the orbit.

    Here n is 2 or 4. The UK block always contributes 2: a UK column fits
    exactly one of demand, supply and monetary policy, so the fourth column
    always doubles one of them. The world block contributes 2 when the
    unidentified global shock itself looks like a demand or an energy shock
    and 1 when it does not. The free sign of each unidentified shock is a
    constant factor and is left out.
    """
    if sign_restrictions is None:
        sign_restrictions = SIGN_RESTRICTIONS
    B = np.asarray(B, dtype=float)
    n = 1
    for block in BLOCKS:
        n *= len(_valid_matchings(_block_T(B, block, sign_restrictions)))
    return n


def permutation_search(
    B: np.ndarray,
    rng: np.random.Generator | None = None,
    sign_restrictions: dict[str, list[tuple[int, int]]] | None = None,
) -> np.ndarray | None:
    """Search within-block column permutations / sign flips for a valid B.

    Within each block (shocks sharing identical zero-restriction sets, so
    relabelling preserves the zeros exactly), all permutations are enumerated
    (blocks have size <= 4); a perfect matching assigns each shock a distinct
    column whose T-entry is nonzero. If several matchings exist one is chosen
    uniformly at random; unrestricted shocks take leftover columns with a
    random +-1 flip. Returns the reassembled B, or None if some block admits
    no valid matching (joint rejection).

    Picking one of several valid relabellings changes the distribution of the
    result; :func:`count_relabellings` gives the correction.
    """
    if rng is None:
        rng = np.random.default_rng()
    if sign_restrictions is None:
        sign_restrictions = SIGN_RESTRICTIONS
    B = np.asarray(B, dtype=float)
    out = np.empty_like(B)

    for block in BLOCKS:
        T = _block_T(B, block, sign_restrictions)
        valid = _valid_matchings(T)
        if not valid:
            return None
        perm = valid[int(rng.integers(len(valid)))]
        for a, j in enumerate(block):
            i = block[perm[a]]
            t = T[a, perm[a]]
            sign = float(t) if t in (1, -1) else float(rng.choice([-1.0, 1.0]))
            out[:, j] = sign * B[:, i]

    # Zeros must survive the relabelling (blocks share zero sets).
    for j, shock in enumerate(SHOCKS):
        for v in ZERO_RESTRICTIONS[shock]:
            assert abs(out[v, j]) < 1e-8, "zero restriction violated after permutation"
    return out


# ---------------------------------------------------------------------------
# Arias, Rubio-Ramirez & Waggoner (2018) importance weights for zero
# restrictions, ported from bsvarSIGNs src/restrictions_zero.cpp
# (zero_restrictions / g_fh / log_volume_element / weight_zero).
#
# Deviations from the C++ reference (documented):
#   * Sigma enters the g.f map through vech(Sigma) (its n(n+1)/2 free
#     entries) rather than the full vec(Sigma) used by bsvarSIGNs. vech is
#     the theoretically correct parameterization of the symmetric Sigma
#     manifold (Arias et al. 2018) and makes D_N exactly square:
#     dim(x) - #zeros rows and columns.
#   * Null-space bases are built from a complete Householder QR of M' (not
#     SVD): within the null space the SVD basis is attached to (numerically)
#     zero singular values and can rotate arbitrarily under the tiny
#     perturbations of finite differencing, while the pivot-free QR basis is
#     deterministic and locally smooth. The volume element is invariant to
#     the (smooth, deterministic) orthonormal basis choice, and draw_Q only
#     uses the basis through the invariant projector N N', so both remain
#     consistent with draw_Q's construction.
# ---------------------------------------------------------------------------


def _null_qr(M: np.ndarray, n: int) -> np.ndarray:
    """Orthonormal null-space basis of M (r x n, full row rank) via complete
    QR of M'. Used only at base points (never differentiated through), so
    LAPACK's discrete basis choices are harmless here."""
    if M.size == 0:
        return np.eye(n)
    Qf, _ = np.linalg.qr(M.T, mode="complete")
    return Qf[:, M.shape[0]:]


def _null_smooth(M: np.ndarray, n: int, ref: np.ndarray) -> np.ndarray:
    """Orthonormal null-space basis of M that is a SMOOTH function of M.

    A complete-QR (or SVD) null basis can jump discretely under tiny
    perturbations of M (LAPACK branch/sign choices), which wrecks the
    finite-difference Jacobian of the g.f map. Instead, project the fixed
    reference vectors `ref` onto null(M) with the smooth projector
    P = I - M'(MM')^{-1}M and Gram-Schmidt them via reduced QR, sign-fixed so
    that diag(R) > 0 -- the unique (hence locally smooth) orthonormalization.
    The volume element is invariant to the orthonormal basis choice.
    """
    dim = n - M.shape[0] if M.size else n
    if M.size == 0:
        G = ref[:, :dim]
    else:
        P = np.eye(n) - M.T @ np.linalg.solve(M @ M.T, M)
        G = P @ ref[:, :dim]
    Qr, R = np.linalg.qr(G)
    return Qr * np.sign(np.diag(R))


def _n_zero_restrictions() -> int:
    return sum(len(v) for v in ZERO_RESTRICTIONS.values())


def _unpack_x(x: np.ndarray, n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    A0 = x[: n * n].reshape(n, n, order="F")
    Aplus = x[n * n:].reshape(m, n, order="F")
    return A0, Aplus


def _zero_fn(x: np.ndarray, n: int, m: int) -> np.ndarray:
    """z(x): the impact-matrix entries restricted to zero, impact = inv(A0)'."""
    A0, _ = _unpack_x(x, n, m)
    impact = np.linalg.inv(A0).T
    order = _shock_order(ZERO_RESTRICTIONS)
    return np.array(
        [impact[v, j] for j in order for v in ZERO_RESTRICTIONS[SHOCKS[j]]]
    )


def _g_fh(x: np.ndarray, n: int, m: int) -> np.ndarray:
    """g.f: x = [vec(A0); vec(A+)] -> [vec(B_coef); vech(Sigma); w_1..w_n].

    w_j are the sphere coordinates of the recursive draw_Q construction, in
    the same processing order (most zeros first): w_j = K_j' q_j, K_j an
    orthonormal basis of the null space of [zero-constraint rows of L;
    previously placed columns of Q], reconstructed deterministically from
    (Sigma, previous columns) exactly as draw_Q's projection subspace.
    """
    A0, Aplus = _unpack_x(x, n, m)
    A0_inv = np.linalg.inv(A0)
    B_coef = Aplus @ A0_inv
    Sigma = np.linalg.inv(A0 @ A0.T)
    Sigma = 0.5 * (Sigma + Sigma.T)
    L = np.linalg.cholesky(Sigma)
    Q = L.T @ A0

    ref = _ref_matrix(n)
    parts = [B_coef.reshape(-1, order="F"), Sigma[np.tril_indices(n)]]
    order = _shock_order(ZERO_RESTRICTIONS)
    prev: list[np.ndarray] = []
    for j in order:
        rows = [L[v, :] for v in ZERO_RESTRICTIONS[SHOCKS[j]]] + prev
        M = np.vstack(rows) if rows else np.empty((0, n))
        Kj = _null_smooth(M, n, ref)
        parts.append(Kj.T @ Q[:, j])
        prev.append(Q[:, j])
    return np.concatenate(parts)


_REF_CACHE: dict[int, np.ndarray] = {}


def _ref_matrix(n: int) -> np.ndarray:
    """Fixed (deterministic) reference vectors for the smooth null bases."""
    if n not in _REF_CACHE:
        _REF_CACHE[n] = np.random.default_rng(20180101).standard_normal((n, n))
    return _REF_CACHE[n]


def _num_jacobian(f, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of f at x."""
    f0 = f(x)
    J = np.empty((f0.size, x.size))
    for i in range(x.size):
        step = h * max(1.0, abs(x[i]))
        xp = x.copy()
        xp[i] += step
        xm = x.copy()
        xm[i] -= step
        J[:, i] = (f(xp) - f(xm)) / (2.0 * step)
    return J


def _zero_batch(A0: np.ndarray) -> np.ndarray:
    """:func:`_zero_fn` for a stack of A0 matrices (b x n x n)."""
    impact = np.linalg.inv(A0)                    # impact[v, j] = inv(A0)[j, v]
    order = _shock_order(ZERO_RESTRICTIONS)
    return np.stack([impact[:, j, v] for j in order
                     for v in ZERO_RESTRICTIONS[SHOCKS[j]]], axis=1)


def _sigma_w_batch(A0: np.ndarray) -> np.ndarray:
    """The [vech(Sigma); w_1..w_n] part of :func:`_g_fh`, for a stack of A0.

    Same steps as _g_fh and _null_smooth, with every factorisation done once
    on the whole stack. This part of the map does not involve A+.
    """
    b, n, _ = A0.shape
    Sigma = np.linalg.inv(A0 @ A0.transpose(0, 2, 1))
    Sigma = 0.5 * (Sigma + Sigma.transpose(0, 2, 1))
    L = np.linalg.cholesky(Sigma)
    Q = L.transpose(0, 2, 1) @ A0
    ref = _ref_matrix(n)
    lower = np.tril_indices(n)
    parts = [Sigma[:, lower[0], lower[1]]]
    prev: list[int] = []
    for j in _shock_order(ZERO_RESTRICTIONS):
        M = np.concatenate([L[:, ZERO_RESTRICTIONS[SHOCKS[j]], :],
                            Q[:, :, prev].transpose(0, 2, 1)], axis=1)
        r = M.shape[1]
        G = np.broadcast_to(ref[:, :n - r], (b, n, n - r))
        if r:
            Mt = M.transpose(0, 2, 1)
            G = G - Mt @ np.linalg.solve(M @ Mt, M @ G)
        Qr, R = np.linalg.qr(G)
        Kj = Qr * np.sign(np.diagonal(R, axis1=1, axis2=2))[:, None, :]
        parts.append((Kj.transpose(0, 2, 1) @ Q[:, :, j, None])[:, :, 0])
        prev.append(j)
    return np.concatenate(parts, axis=1)


def _batch_jacobian(f, A0: np.ndarray, h: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of f with respect to vec(A0), with the
    steps of :func:`_num_jacobian` and all points evaluated in one call."""
    n = A0.shape[0]
    x = A0.reshape(-1, order="F")
    step = h * np.maximum(1.0, np.abs(x))
    points = np.concatenate([x + np.diag(step), x - np.diag(step)])
    # each row is vec(A0) by columns
    F = f(points.reshape(-1, n, n).transpose(0, 2, 1))
    return ((F[:x.size] - F[x.size:]) / (2.0 * step[:, None])).T


# The weight's log det(G' G) squares the condition number of G, and a badly
# conditioned Sigma gives a finite but wrong value before it gives an error.
# In every published recipe the largest value over all posterior draws is below
# 1e4 (24 December 2026).
MAX_SIGMA_CONDITION = 1e5


def _require_impact_zeros(n: int) -> None:
    """Raise unless every zero restriction is a plain variable index, which
    means a zero in that row of the impact matrix. Anything else, such as a
    (variable, horizon) pair, is not covered by log_importance_weight."""
    for shock, rows in ZERO_RESTRICTIONS.items():
        for v in rows:
            if (isinstance(v, bool) or not isinstance(v, (int, np.integer))
                    or not 0 <= v < n):
                raise NotImplementedError(
                    f"zero restriction {v!r} on {shock} is not an impact "
                    "restriction (a variable index); the importance weight "
                    "drops the lag coefficients and holds only for those")


def log_importance_weight(draw_or_coefs, Q: np.ndarray) -> float:
    """Log Arias et al. (2018) importance weight for an accepted (draw, Q).

    Parameters
    ----------
    draw_or_coefs : PosteriorDraw-like with .Sigma, or a tuple
        (B_coef, Sigma) with B_coef the m x n reduced-form coefficient
        matrix. The weight does not depend on the coefficients (see below).
    Q : the FINAL (relabelled) orthogonal matrix from the permutation step.

    Returns log w = log ve_f - log ve_gf with
    log ve_f = -(2n+m+1) log|det A0|, A0 = inv(chol(Sigma,lower)') Q, and
    log ve_gf = 0.5 log det(D_N' D_N), D_N = D_{g.f} @ null(D_z).

    The lag coefficients drop out. In g.f (:func:`_g_fh`) A+ enters only
    through B_coef = A+ inv(A0), and the zero restrictions do not involve A+.
    With x = [vec(A0); vec(A+)] this gives

        D_N = [ *   inv(A0)' (x) I_m ]      G = D_{[vech(Sigma); w]} N0,
              [ G   0                ]      N0 = null(D_z with respect to A0).

    The top right block is square, so column operations remove "*" and
    0.5 log det(D_N' D_N) = -m log|det A0| + 0.5 log det(G' G). The m terms
    cancel, leaving log w = -(2n+1) log|det A0| - 0.5 log det(G' G). Only the
    n^2 columns for A0 need finite differences, instead of n(n+m).

    This needs three things: A+ enters g.f only through B_coef; the map from
    A+ to B_coef is linear and invertible given A0; and every zero restriction
    is on the impact matrix, a function of A0 alone, with A+ unrestricted. A
    zero at a later horizon, in the long run or on A+ itself would bring the
    lag columns back, and this function would be wrong. It therefore raises
    NotImplementedError for any restriction that is not an impact zero.

    Accuracy. log det(G' G) works with the square of G's condition number.
    That is harmless for posterior draws but not for a nearly singular Sigma,
    so a Sigma with a condition number over MAX_SIGMA_CONDITION raises
    LinAlgError, and identify() drops and counts the draw.
    """
    Sigma = np.asarray(draw_or_coefs[1] if isinstance(draw_or_coefs, tuple)
                       else draw_or_coefs.Sigma, dtype=float)
    n = Sigma.shape[0]
    _require_impact_zeros(n)
    cond = np.linalg.cond(Sigma)
    if not cond <= MAX_SIGMA_CONDITION:
        raise np.linalg.LinAlgError(
            f"Sigma has condition number {cond:.1e}, over "
            f"{MAX_SIGMA_CONDITION:.0e}: its importance weight is not reliable")
    A0 = np.linalg.solve(np.linalg.cholesky(Sigma).T, Q)  # inv(chol') @ Q

    Dz = _batch_jacobian(_zero_batch, A0)
    D = _batch_jacobian(_sigma_w_batch, A0)
    # Dimension consistency (Arias et al. 2018): each w_j is a unit vector
    # (one redundant coordinate), so the image has n more coordinates than
    # the restricted manifold has dimensions, and G has full column rank.
    assert D.shape[0] - n == n * n - Dz.shape[0], (D.shape, Dz.shape)
    G = D @ _null_qr(Dz, n * n)

    # A rank-deficient G gives log det = -inf and hence an INFINITE weight,
    # which would then make `lw - lw.max()` NaN for every draw and silently
    # destroy the whole weighted posterior. slogdet signals this by returning
    # 0/-inf/NaN with a RuntimeWarning rather than raising, so check
    # explicitly; identify() drops such draws.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        _, logdet_A0 = np.linalg.slogdet(A0)
        sign_G, ld = np.linalg.slogdet(G.T @ G)
    out = -(2 * n + 1) * logdet_A0 - 0.5 * ld
    if not (np.isfinite(logdet_A0) and np.isfinite(ld) and sign_G > 0
            and np.isfinite(out)):
        raise np.linalg.LinAlgError(
            "degenerate volume element in the Arias et al. (2018) importance "
            "weight (rank-deficient D_N or singular A0)"
        )
    return float(out)


def importance_weight(draw_or_coefs, Q: np.ndarray) -> float:
    """exp of :func:`log_importance_weight`; normalize across draws downstream.

    Weights are only defined up to a common constant, so compute in log
    space, subtract the max across accepted draws before exponentiating if
    overflow is a concern (identify() does this).
    """
    return float(np.exp(log_importance_weight(draw_or_coefs, Q)))


def ess(weights) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2."""
    w = np.asarray(weights, dtype=float)
    s = w.sum()
    return float(s * s / (w * w).sum()) if w.size else 0.0


# Below these thresholds, weighted quantile bands are typically noisy and
# asymmetric; results should carry an explicit warning.
#
# These are a FLOOR for the median, not a publication standard for the tails.
# Measured on this dataset by re-running the full production pipeline
# (estimate -> sign-identify -> importance-weight -> 5 stochastic paths per
# accepted draw -> weighted quantiles of YoY GDP and CPI) with six independent
# seeds, the Monte-Carlo standard deviation of the published band was:
#
#   proposal draws   accepted   ESS   sd of the 90% band WIDTH
#   1,000               79       36   5 - 11 % of the width
#   3,000              219      100   3 -  5 %
#   6,000              435      197   2 -  4 %
#
# So ESS = 100 -- this floor -- still leaves 3-5% Monte-Carlo error on a 90%
# band and about +-0.25pp on a lower 90% edge. Anything publishing 5th/95th
# percentiles should target several times this; the site's ~5,900-draw
# archive gate (ESS ~ 200) is the more appropriate standard and is not
# superseded by clearing these floors.
MIN_RELIABLE_ACCEPTED = 100
MIN_RELIABLE_ESS = 100.0


def weak_inference_warnings(n_accepted: int, ess_value: float,
                            n_draws: int | None = None) -> list[str]:
    """Human-readable warnings when identification output is too thin.

    Returns a (possibly empty) list of warning strings. Emitted when fewer
    than ``MIN_RELIABLE_ACCEPTED`` draws survive the sign-restriction
    accept/reject or the importance-weight ESS falls below
    ``MIN_RELIABLE_ESS``. Includes a concrete draw-count recommendation
    scaled from the observed acceptance/ESS yield when ``n_draws`` is given.
    """
    warnings: list[str] = []
    rec = None
    if n_draws and n_draws > 0:
        # Draws needed so that the scarcer of (accepted, ESS) reaches its
        # threshold at the observed yield, with 50% headroom.
        yields = []
        if n_accepted > 0:
            yields.append(MIN_RELIABLE_ACCEPTED / (n_accepted / n_draws))
            if ess_value > 0:
                yields.append(MIN_RELIABLE_ESS / (ess_value / n_draws))
        if yields:
            rec = int(np.ceil(1.5 * max(yields) / 100.0) * 100)
    suffix = (f" Re-run with draws >= {max(rec, n_draws or 0)}."
              if rec is not None else " Re-run with a higher draw count.")
    if n_accepted < MIN_RELIABLE_ACCEPTED:
        warnings.append(
            f"Weak identification sample: only {n_accepted} accepted draws "
            f"(< {MIN_RELIABLE_ACCEPTED}); posterior bands may be noisy and "
            f"asymmetric." + suffix
        )
    if ess_value < MIN_RELIABLE_ESS:
        warnings.append(
            f"Low importance-weight effective sample size (ESS = "
            f"{ess_value:.1f} < {MIN_RELIABLE_ESS:.0f}); weighted quantiles "
            f"are dominated by few draws and may be unreliable." + suffix
        )
    return warnings


def identify(
    posterior_draws,
    rng: np.random.Generator | None = None,
    target_accepted: int | None = None,
    max_tries_per_draw: int | None = None,  # deprecated, ignored (one Q per draw)
    compute_weights: bool = True,
) -> list[tuple[object, np.ndarray, float]]:
    """Identify structural impact matrices with joint (Sigma, Q) accept/reject.

    Exactly ONE Q is attempted per posterior draw (Arias, Rubio-Ramirez,
    Shin & Waggoner 2024: per-draw retries target the wrong distribution).
    After the Chan-Matthes-Yu blockwise permutation search, failures discard
    the posterior draw entirely. Returns a list of (draw, B, w) triples where
    w is the Arias et al. (2018) zero-restriction importance weight times the
    number of valid relabellings of the draw (:func:`count_relabellings`)
    (normalized to mean 1 across accepted draws; all 1.0 if
    compute_weights=False). The acceptance fraction is logged and stored in
    ``identify.last_acceptance_rate``.

    ``max_tries_per_draw`` is accepted for backwards compatibility but
    ignored; ``target_accepted`` optionally caps the number of accepted
    draws.
    """
    import logging

    if rng is None:
        rng = np.random.default_rng()
    accepted: list[tuple[object, np.ndarray]] = []
    log_ws: list[float] = []
    attempted = 0
    degenerate_weights = 0
    for draw in posterior_draws:
        if target_accepted is not None and len(accepted) >= target_accepted:
            break
        attempted += 1
        Q = draw_Q(draw.Sigma, rng)
        L = np.linalg.cholesky(np.asarray(draw.Sigma, dtype=float))
        B = permutation_search(L @ Q, rng)
        if B is None:
            continue  # joint rejection of (Sigma, Q)
        if compute_weights:
            Q_final = np.linalg.solve(L, B)  # relabelled Q
            try:
                lw = log_importance_weight(draw, Q_final)
            except np.linalg.LinAlgError:
                # One degenerate volume element must not contaminate the rest:
                # an infinite log-weight makes `lw - lw.max()` NaN for EVERY
                # draw. Drop the draw and count it.
                degenerate_weights += 1
                continue
            # one of n valid relabellings was kept, so weight by n
            log_ws.append(lw + np.log(count_relabellings(B)))
        else:
            log_ws.append(0.0)
        accepted.append((draw, B))

    rate = len(accepted) / attempted if attempted else 0.0
    identify.last_acceptance_rate = rate
    logging.getLogger(__name__).info(
        "identify: accepted %d/%d posterior draws (%.1f%%)",
        len(accepted), attempted, 100 * rate,
    )
    if degenerate_weights:
        logging.getLogger(__name__).warning(
            "identify: dropped %d draw(s) with a degenerate importance weight",
            degenerate_weights,
        )
    if not accepted:
        identify.last_diagnostics = {
            "attempted": attempted, "accepted": 0, "acceptance_rate": rate,
            "ess": 0.0, "degenerate_weights": degenerate_weights,
            "warnings": weak_inference_warnings(0, 0.0, attempted),
        }
        return []
    lw = np.asarray(log_ws)
    w = np.exp(lw - lw.max())
    w *= len(w) / w.sum()  # normalize to mean 1
    ess_value = ess(w)
    identify.last_diagnostics = {
        "attempted": attempted,
        "accepted": len(accepted),
        "acceptance_rate": rate,
        "ess": ess_value,
        "degenerate_weights": degenerate_weights,
        "warnings": weak_inference_warnings(len(accepted), ess_value,
                                            attempted),
    }
    for msg in identify.last_diagnostics["warnings"]:
        logging.getLogger(__name__).warning("identify: %s", msg)
    return [(draw, B, float(wi)) for (draw, B), wi in zip(accepted, w)]


identify.last_acceptance_rate = None
identify.last_diagnostics = None


def structural_shocks(B: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Structural shocks eps_t = inv(B) @ u_t.

    `residuals` is (T, k) with rows u_t'; returns (T, k) with rows eps_t'.
    """
    return np.linalg.solve(B, np.asarray(residuals, dtype=float).T).T
