import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import boe_var.identification as ident  # noqa: E402
from boe_var.identification import (  # noqa: E402
    BLOCKS,
    K,
    SHOCKS,
    SIGN_RESTRICTIONS,
    ZERO_RESTRICTIONS,
    check_signs,
    draw_B,
    draw_Q,
    ess,
    identify,
    importance_weight,
    log_importance_weight,
    permutation_search,
    structural_shocks,
)


def random_spd(rng, k=K):
    A = rng.standard_normal((k, k))
    return A @ A.T + k * np.eye(k)


def restriction_consistent_sigma(rng):
    """Sigma = B0 B0' with B0 satisfying all zero/sign restrictions, so the
    sign-acceptance region has non-trivial probability mass. The two
    unidentified shocks get a loading of their own (exchange rate, CPI
    energy): without one their columns are near zero and Sigma is close to
    singular, over ident.MAX_SIGMA_CONDITION for some seeds."""
    B0 = 0.05 * rng.standard_normal((K, K))
    for j, shock in enumerate(SHOCKS):
        for v, s in SIGN_RESTRICTIONS[shock]:
            B0[v, j] = s * 1.0
        for v in ZERO_RESTRICTIONS[shock]:
            B0[v, j] = 0.0
    B0[4, SHOCKS.index("unident_global")] = 1.0
    B0[6, SHOCKS.index("unident_uk")] = 1.0
    return B0 @ B0.T


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def test_zero_restriction_pattern_satisfies_the_arrw_rank_condition():
    """Arias, Rubio-Ramirez & Waggoner (2018) require that, with columns
    ordered by decreasing number of zero restrictions z_1 >= ... >= z_n, every
    z_j <= n - j. Otherwise the recursive null-space construction runs out of
    dimensions and the model is not exactly identified by the pattern.

    Table 2 gives z = (3, 3, 3, 3, 1, 0, 0, 0) against n - j = (7, ..., 0), so
    the condition holds with room to spare. This is a property of the
    RESTRICTIONS, not of any draw, so it is checked once and directly rather
    than being inferred from draw_Q happening not to raise.
    """
    order = ident._shock_order(ZERO_RESTRICTIONS)
    z = [len(ZERO_RESTRICTIONS[SHOCKS[j]]) for j in order]
    assert z == sorted(z, reverse=True), "columns are not ordered most-zeros-first"
    for j, zj in enumerate(z, start=1):
        assert zj <= K - j, (
            f"column {j} carries {zj} zero restrictions but only {K - j} "
            "free dimensions remain; the pattern is not ARRW-admissible")
    # and the total count matches what the weight's dimension check assumes
    assert sum(z) == ident._n_zero_restrictions() == 13


def test_restrictions_are_imposed_on_impact_only(rng):
    """The paper restricts only the impact matrix B: no restriction is placed
    on any later horizon of the impulse response. Guard against a future
    change that quietly starts constraining horizon 1+, which would be a
    different identification scheme.
    """
    from boe_var import analysis

    Sigma = restriction_consistent_sigma(rng)
    B = None
    while B is None:
        B = draw_B(Sigma, rng)
    draw = SimpleNamespace(
        k=K, lags=1, Pi=np.hstack([0.5 * np.eye(K), np.zeros((K, 1))]),
        Sigma=Sigma, companion=lambda: 0.5 * np.eye(K),
    )
    resp = analysis.irf(draw, B, horizons=5)
    for j, shock in enumerate(SHOCKS):
        for v, s in SIGN_RESTRICTIONS[shock]:
            assert s * resp[v, j, 0] > 0        # impact is restricted
        for v in ZERO_RESTRICTIONS[shock]:
            assert abs(resp[v, j, 0]) < 1e-9
    # With a diagonal, positive companion the later horizons are just scaled
    # impacts, so the only way to show "unrestricted" is that the machinery
    # never inspects them: check_signs must accept a B whose later horizons
    # are arbitrary, which it does because it is a function of B alone.
    import inspect
    src = inspect.getsource(ident.check_signs)
    assert "horizon" not in src and "Psi" not in src


def test_B_factorizes_sigma_and_Q_orthogonal(rng):
    Sigma = random_spd(rng)
    Q = draw_Q(Sigma, rng)
    assert np.allclose(Q @ Q.T, np.eye(K), atol=1e-8)
    assert np.allclose(Q.T @ Q, np.eye(K), atol=1e-8)
    B = np.linalg.cholesky(Sigma) @ Q
    assert np.allclose(B @ B.T, Sigma, atol=1e-8)


def test_zero_restrictions_hold(rng):
    Sigma = random_spd(rng)
    for _ in range(20):
        Q = draw_Q(Sigma, rng)
        B = np.linalg.cholesky(Sigma) @ Q
        for j, shock in enumerate(SHOCKS):
            for v in ZERO_RESTRICTIONS[shock]:
                assert abs(B[v, j]) < 1e-10, (shock, v, B[v, j])


def test_accepted_draws_satisfy_signs(rng):
    Sigma = restriction_consistent_sigma(rng)
    accepted = 0
    for _ in range(20000):
        B = draw_B(Sigma, rng)
        if B is None:
            continue
        accepted += 1
        for j, shock in enumerate(SHOCKS):
            for v, s in SIGN_RESTRICTIONS[shock]:
                assert s * B[v, j] > 0
        # zeros still hold after normalization flips
        for j, shock in enumerate(SHOCKS):
            for v in ZERO_RESTRICTIONS[shock]:
                assert abs(B[v, j]) < 1e-10
        if accepted >= 3:
            break
    assert accepted >= 1


def test_infeasible_restriction_never_accepts(rng):
    # Contradictory: uk_gdp response to world_demand both > 0 and < 0.
    infeasible = {s: list(r) for s, r in SIGN_RESTRICTIONS.items()}
    infeasible["world_demand"] = [(7, +1), (7, -1)]
    Sigma = random_spd(rng)
    L = np.linalg.cholesky(Sigma)
    for _ in range(200):
        B = L @ draw_Q(Sigma, rng)
        assert check_signs(B, infeasible) is None


def test_identify_returns_triples(rng):
    Sigma = restriction_consistent_sigma(rng)
    draws = [SimpleNamespace(Sigma=Sigma) for _ in range(400)]
    out = identify(draws, rng=rng, target_accepted=3)
    assert 0 < len(out) <= 3
    for draw, B, w in out:
        assert np.allclose(B @ B.T, draw.Sigma, atol=1e-8)
        assert check_signs(B) is not None
        assert np.isfinite(w) and w > 0
    assert 0.0 < identify.last_acceptance_rate <= 1.0


# ---------------------------------------------------------------------------
# Chan-Matthes-Yu blockwise permutation search
# ---------------------------------------------------------------------------


def satisfying_B(rng):
    """A B that satisfies all zero and sign restrictions exactly."""
    B = 0.05 * rng.standard_normal((K, K))
    for j, shock in enumerate(SHOCKS):
        for v, s in SIGN_RESTRICTIONS[shock]:
            B[v, j] = s * 1.0
        for v in ZERO_RESTRICTIONS[shock]:
            B[v, j] = 0.0
    return B


def shuffle_within_blocks(B, rng):
    out = B.copy()
    for block in BLOCKS:
        perm = rng.permutation(len(block))
        for a, j in enumerate(block):
            out[:, j] = rng.choice([-1.0, 1.0]) * B[:, block[perm[a]]]
    return out


def test_permutation_search_recovers_shuffled_columns(rng):
    B0 = satisfying_B(rng)
    for _ in range(10):
        shuffled = shuffle_within_blocks(B0, rng)
        found = permutation_search(shuffled, rng)
        assert found is not None
        assert check_signs(found) is not None
        for j, shock in enumerate(SHOCKS):
            for v in ZERO_RESTRICTIONS[shock]:
                assert abs(found[v, j]) < 1e-10
            for v, s in SIGN_RESTRICTIONS[shock]:
                assert s * found[v, j] > 0


def test_permutation_search_rejects_infeasible(rng):
    B = satisfying_B(rng)
    # Make every UK-block column violate uk_demand ((3,+),(5,+),(7,+))
    # both as-is and negated: pattern (+, +, -) fails, negation (-,-,+) fails.
    for j in [4, 5, 6, 7]:
        B[3, j], B[5, j], B[7, j] = 1.0, 1.0, -1.0
    assert permutation_search(B, rng) is None


def test_identify_one_Q_per_draw(rng, monkeypatch):
    calls = {"n": 0}
    orig = ident.draw_Q

    def counting_draw_Q(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(ident, "draw_Q", counting_draw_Q)
    draws = [SimpleNamespace(Sigma=random_spd(rng)) for _ in range(25)]
    ident.identify(draws, rng=rng)
    assert calls["n"] == 25


# ---------------------------------------------------------------------------
# Arias et al. (2018) importance weights
# ---------------------------------------------------------------------------


def test_weight_positive_finite_and_ve_f_term(rng):
    Sigma = random_spd(rng)
    Q = draw_Q(Sigma, rng)
    n, m = K, 0
    log_w = log_importance_weight((np.zeros((0, K)), Sigma), Q)
    assert np.isfinite(log_w)
    w = importance_weight((np.zeros((0, K)), Sigma), Q)
    assert np.isfinite(w) and w > 0

    # log ve_f = -(2n+m+1) log|det A0|, computed independently
    L = np.linalg.cholesky(Sigma)
    A0 = np.linalg.solve(L.T, Q)
    log_ve_f = -(2 * n + m + 1) * np.log(abs(np.linalg.det(A0)))
    d = n * (n + m)
    x = np.concatenate([A0.reshape(-1, order="F"), np.zeros(0)])
    gf0 = ident._g_fh(x, n, m)
    n_zeros = ident._n_zero_restrictions()
    # dimension consistency: image dim (each w_j has one redundant sphere
    # coordinate) equals dim(x) - #zeros
    assert gf0.size - n == d - n_zeros
    Dz = ident._num_jacobian(lambda v: ident._zero_fn(v, n, m), x)
    Dgf = ident._num_jacobian(lambda v: ident._g_fh(v, n, m), x)
    DN = Dgf @ ident._null_qr(Dz, d)
    # slogdet forms the raw determinant internally for the sign, which
    # under/overflows on this large Gram matrix; the log-determinant is fine.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_ve_gf = 0.5 * np.linalg.slogdet(DN.T @ DN)[1]
    assert np.isclose(log_w, log_ve_f - log_ve_gf, rtol=1e-8, atol=1e-8)


def test_weight_with_coefficients(rng):
    """Weight is finite/positive when a reduced-form coefficient block (m>0)
    is present, via a PosteriorDraw-like object."""
    Sigma = random_spd(rng)
    m = 3
    draw = SimpleNamespace(Sigma=Sigma, Pi=0.1 * rng.standard_normal((K, m)))
    Q = draw_Q(Sigma, rng)
    lw = log_importance_weight(draw, Q)
    assert np.isfinite(lw)


def test_weight_invariant_to_within_block_permutation(rng):
    Sigma = random_spd(rng)
    Q = draw_Q(Sigma, rng)
    coefs = (np.zeros((0, K)), Sigma)
    lw = log_importance_weight(coefs, Q)

    # permute block A columns {0,1,3} and flip a sign in the UK block
    Q2 = Q.copy()
    Q2[:, [0, 1, 3]] = Q[:, [3, 0, 1]]
    Q2[:, 5] = -Q[:, 5]
    lw2 = log_importance_weight(coefs, Q2)
    assert np.isclose(lw, lw2, rtol=1e-4, atol=1e-4)

    # permutation within the UK block {4,5,6,7}
    Q3 = Q.copy()
    Q3[:, [4, 5, 6, 7]] = Q[:, [6, 7, 4, 5]]
    lw3 = log_importance_weight(coefs, Q3)
    assert np.isclose(lw, lw3, rtol=1e-4, atol=1e-4)


def test_ess():
    assert np.isclose(ess([1.0, 1.0, 1.0, 1.0]), 4.0)
    assert np.isclose(ess([1.0, 0.0, 0.0]), 1.0)
    assert ess([]) == 0.0


def test_end_to_end_smoke_with_weights(rng):
    Sigma = restriction_consistent_sigma(rng)
    draws = [
        SimpleNamespace(Sigma=Sigma, Pi=0.05 * rng.standard_normal((K, 2)))
        for _ in range(200)
    ]
    out = identify(draws, rng=rng, target_accepted=2)
    assert len(out) >= 1
    ws = [w for _, _, w in out]
    assert all(np.isfinite(w) and w > 0 for w in ws)
    assert np.isclose(np.mean(ws), 1.0)  # normalized to mean 1
    n_eff = ess(ws)
    assert 0 < n_eff <= len(ws)
    for draw, B, _ in out:
        assert np.allclose(B @ B.T, draw.Sigma, atol=1e-8)
        assert check_signs(B) is not None


def test_structural_shocks_roundtrip(rng):
    Sigma = random_spd(rng)
    B = np.linalg.cholesky(Sigma) @ draw_Q(Sigma, rng)
    eps = rng.standard_normal((30, K))
    u = eps @ B.T
    assert np.allclose(structural_shocks(B, u), eps, atol=1e-8)


def test_identify_diagnostics_and_weak_inference_warnings(rng):
    from boe_var.bvar import PosteriorDraw
    from boe_var.identification import (
        ess, identify, weak_inference_warnings)

    # Diagnostics attached after a run (tiny run -> warnings expected).
    k = len(ident.VARIABLES)
    draws = []
    rng2 = np.random.default_rng(0)
    for _ in range(30):
        A = rng2.standard_normal((k, k + 4))
        Sigma = A @ A.T / (k + 4)
        draws.append(PosteriorDraw(Pi=np.zeros((k, k + 1)), Sigma=Sigma,
                                   lags=1, k=k))
    triples = identify(draws, rng=rng, compute_weights=False)
    diag = identify.last_diagnostics
    assert diag["attempted"] == 30
    assert diag["accepted"] == len(triples)
    if triples:
        w = np.array([t[2] for t in triples])
        assert diag["ess"] == pytest.approx(ess(w))
    assert isinstance(diag["warnings"], list)
    # 30 attempts can never satisfy the >=100 thresholds.
    assert diag["warnings"]

    # Threshold behavior of the helper itself.
    assert weak_inference_warnings(500, 500.0, 1000) == []
    msgs = weak_inference_warnings(24, 7.4, 300)
    assert len(msgs) == 2
    assert any("24 accepted" in m for m in msgs)
    assert any("ESS = 7.4" in m for m in msgs)
    assert all("draws >=" in m for m in msgs)
    # ESS-only warning.
    msgs = weak_inference_warnings(150, 40.0, 1000)
    assert len(msgs) == 1 and "ESS" in msgs[0]


# ---------------------------------------------------------------------------
# Several valid relabellings: the permutation step needs a weight
# ---------------------------------------------------------------------------


def _global_shock_looks_identified(B):
    """Column 3 (unidentified global) fits demand or energy, up to sign."""
    col = B[:, ident.SHOCKS.index("unident_global")]
    return any(all(f * s * col[v] > 0 for v, s in SIGN_RESTRICTIONS[shock])
               for shock in ("world_demand", "world_energy") for f in (1, -1))


def test_relabelling_weight_matches_plain_rejection_sampling(monkeypatch):
    """The permutation search must target the same distribution as drawing a
    rotation and keeping it only if it satisfies the signs as drawn.

    Sigma is made up and fixed. Only world demand and world energy carry
    signs, so plain rejection keeps enough draws. The statistic is the share
    of draws whose unidentified global shock looks like one of those two:
    exactly the draws with a second valid relabelling. Runs through
    ``identify``, with the zero-restriction weight switched off because plain
    rejection does not have it either.
    """
    signs = {k: v if k in ("world_demand", "world_energy") else []
             for k, v in SIGN_RESTRICTIONS.items()}
    monkeypatch.setattr(ident, "SIGN_RESTRICTIONS", signs)
    monkeypatch.setattr(ident, "log_importance_weight", lambda d, Q: 0.0)
    demand = np.array([1, 1, 0.5, 0, 0, 1, 1, 1.0])
    energy = np.array([1, -1, -1, 0, 0, -1, -1, 1.0])
    Sigma = (0.36 * np.eye(K) + 1.5 * np.outer(demand, demand)
             + 1.5 * np.outer(energy, energy))
    n = 8000
    L = np.linalg.cholesky(Sigma)
    rng = np.random.default_rng(1)
    plain = []
    for _ in range(n):
        B = check_signs(L @ draw_Q(Sigma, rng), signs)
        if B is not None:
            plain.append(_global_shock_looks_identified(B))
    out = identify([SimpleNamespace(Sigma=Sigma)] * n,
                   rng=np.random.default_rng(2))
    hit = np.array([_global_shock_looks_identified(B) for _, B, _ in out],
                   dtype=float)
    w = np.array([w for _, _, w in out])

    target = np.mean(plain)
    se = np.sqrt(target * (1 - target) / len(plain)
                 + np.average((hit - target) ** 2, weights=w) / ident.ess(w))
    assert abs(np.average(hit, weights=w) - target) < 3 * se
    # without the count, the same draws miss by far more than sampling noise
    assert abs(hit.mean() - target) > 8 * se


def test_count_relabellings_on_known_matrices(rng):
    B = satisfying_B(rng)
    demand, energy = B[:, 0].copy(), B[:, 1].copy()
    # a UK column always fits one of the three UK shocks
    B[[3, 5, 7], 7] = [1.0, 1.0, 1.0]
    B[:, 3] = 0.05 * np.array([1, -1, 1, 1, 1, 1, -1, 1.0])   # fits neither
    assert ident.count_relabellings(B) == 2
    for col in (demand, -energy):
        B[:, 3] = col
        assert ident.count_relabellings(B) == 4
        shuffled = shuffle_within_blocks(B, rng)
        assert ident.count_relabellings(shuffled) == 4


def test_forecast_evaluations_do_not_use_identification(monkeypatch):
    """Coverage and rolling accuracy score the reduced-form VAR. They must
    run, and give the same numbers, when every identification function is
    unusable, so a change in the weights cannot move them."""
    import importlib
    import sys
    from pathlib import Path

    from boe_var.data import load_data
    from boe_var.evaluation import rolling_origin_evaluation

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    try:
        cov = importlib.import_module("run_coverage_evaluation")
    finally:
        sys.path.pop(0)
    y = load_data().to_numpy(float)

    def results():
        hits, _ = cov.run_coverage(y, first_origin=126, n_draws=20)
        roll = rolling_origin_evaluation(y, horizons=8, first_origin=126)
        return hits[90], np.array([r["bvar_rmse"] for r in roll["horizons"]])

    before = results()

    def broken(*args, **kwargs):
        raise AssertionError("identification was called")

    for name in ("identify", "draw_Q", "permutation_search", "check_signs",
                 "count_relabellings", "log_importance_weight"):
        monkeypatch.setattr(ident, name, broken)
    for a, b in zip(before, results()):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("script", [
    "run_coverage_evaluation", "run_coverage_by_origin",
    "run_lambda_sensitivity", "run_covid_volatility_evaluation",
    "run_satellite_validation"])
def test_reduced_form_scripts_never_name_the_identification_code(script):
    """Their committed results cannot depend on the importance weights."""
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / f"{script}.py"
    used = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            used.update([node.module or "", *(a.name for a in node.names)])
    assert not used & {"identify", "identification", "boe_var.identification",
                       "permutation_search", "log_importance_weight",
                       "count_relabellings"}
