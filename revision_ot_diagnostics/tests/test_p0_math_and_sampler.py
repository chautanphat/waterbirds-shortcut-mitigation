"""P0 Mathematical, Sampler, and Source-Occupancy Unit Tests (CONTRACT Section 3.2)."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
POTER_ROOT = REPO_ROOT / "baselines" / "poter"
if str(POTER_ROOT) not in sys.path:
    sys.path.insert(0, str(POTER_ROOT))

import ot_reweight as otr


def ess_from_probs(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    p = p / np.sum(p)
    return float(1.0 / np.sum(p * p))


def decompose_ess(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    assert np.all(p >= 0.0)
    total = float(np.sum(p))
    assert abs(total - 1.0) <= 1e-8
    N = len(p)
    classes = np.unique(y)
    q = {}
    E_y = {}
    e_y = {}
    chi2_y = {}
    n_y = {}
    for c in classes:
        m = (y == c)
        n_c = int(m.sum())
        q_c = float(np.sum(p[m]))
        assert q_c > 0.0
        r_c = p[m] / q_c
        assert abs(float(np.sum(r_c)) - 1.0) <= 1e-8
        E_c = float(1.0 / np.sum(r_c * r_c))
        e_c = E_c / n_c
        u_c = 1.0 / n_c
        chi2_direct = float(np.sum(u_c * ((r_c / u_c) - 1.0) ** 2))
        chi2_alg = (1.0 / e_c) - 1.0
        assert abs(chi2_direct - chi2_alg) <= 1e-10
        q[int(c)] = q_c
        E_y[int(c)] = E_c
        e_y[int(c)] = e_c
        chi2_y[int(c)] = chi2_direct
        n_y[int(c)] = n_c
    E_direct = float(1.0 / np.sum(p * p))
    E_identity = float(1.0 / sum((q[c] ** 2) / E_y[c] for c in q))
    E_max = float(1.0 / sum((q[c] ** 2) / n_y[c] for c in q))
    return {
        "N": N,
        "E": E_direct,
        "E_identity": E_identity,
        "E_max": E_max,
        "q": q,
        "E_y": E_y,
        "e_y": e_y,
        "chi2_y": chi2_y,
        "n_y": n_y,
    }


def expected_unique_occupancy(probs: np.ndarray, draws: int) -> float:
    """Stable log1p/expm1 implementation of sum_i [1 - (1 - p_i)^M]."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.clip(p, 0.0, 1.0)
    out = np.empty_like(p)
    one_mask = p >= 1.0
    out[one_mask] = 1.0
    nz = ~one_mask
    # 1 - (1 - p)^M = -expm1(M * log1p(-p))
    out[nz] = -np.expm1(draws * np.log1p(-p[nz]))
    return float(np.sum(out))


def expected_unique_sources(probs: np.ndarray, source_ids: np.ndarray, draws: int) -> float:
    """Aggregate probabilities per distinct source s, then compute sum_s [1 - (1 - P_s)^M]."""
    p = np.asarray(probs, dtype=np.float64)
    s = np.asarray(source_ids)
    _, inv = np.unique(s, return_inverse=True)
    agg = np.bincount(inv, weights=p)
    return expected_unique_occupancy(agg, draws)


def test_uniform_and_onehot_limits():
    N = 400
    y = np.repeat(np.arange(4), 100)
    # Uniform
    p_u = np.full(N, 1.0 / N, dtype=np.float64)
    d_u = decompose_ess(p_u, y)
    assert math.isclose(d_u["E"], N, rel_tol=1e-12)
    assert math.isclose(d_u["E"], d_u["E_identity"], rel_tol=1e-12)
    assert math.isclose(d_u["E_max"], N, rel_tol=1e-12)
    for c in range(4):
        assert math.isclose(d_u["e_y"][c], 1.0, abs_tol=1e-12)
        assert math.isclose(d_u["chi2_y"][c], 0.0, abs_tol=1e-12)

    # Near one-hot within each class (equal class mass)
    p_oh = np.full(N, 1e-15, dtype=np.float64)
    for c in range(4):
        p_oh[c * 100] = 0.25
    p_oh /= p_oh.sum()
    d_oh = decompose_ess(p_oh, y)
    assert math.isclose(d_oh["E"], 4.0, rel_tol=1e-9)
    assert math.isclose(d_oh["E"], d_oh["E_identity"], rel_tol=1e-12)
    for c in range(4):
        assert math.isclose(d_oh["E_y"][c], 1.0, rel_tol=1e-9)


def test_nonuniform_q_and_unequal_counts_identity():
    rng = np.random.default_rng(12345)
    counts = [125, 375, 500, 1000]
    y = np.concatenate([np.full(n, c) for c, n in enumerate(counts)])
    q_target = np.array([0.10, 0.20, 0.30, 0.40])
    p = np.zeros(len(y), dtype=np.float64)
    for c, n in enumerate(counts):
        raw = rng.gamma(shape=1.5, scale=1.0, size=n)
        p[y == c] = q_target[c] * (raw / raw.sum())
    d = decompose_ess(p, y)
    assert math.isclose(d["E"], d["E_identity"], rel_tol=1e-12)
    assert d["E"] <= d["E_max"] + 1e-12
    for c in range(4):
        assert math.isclose(d["q"][c], q_target[c], abs_tol=1e-12)


def test_8x_harmonic_mean_exact_and_feasible_ceiling():
    counts = np.array([125, 375, 500, 1000], dtype=np.float64)
    N = int(counts.sum())
    K = len(counts)
    hm = K / np.sum(1.0 / counts)
    am = N / K
    hm_over_am = hm / am
    assert math.isclose(hm_over_am, 0.5853658536585366, rel_tol=1e-12)

    tau = 0.43
    matched_rel = tau * hm_over_am
    matched_E = matched_rel * N
    assert math.isclose(matched_rel, 0.25170731707317074, rel_tol=1e-12)
    assert math.isclose(matched_E, 503.4146341463415, rel_tol=1e-12)

    # Verify actual ot_reweight solver reproduces exact identity on synthetic 8x potentials
    rng = np.random.default_rng(2026)
    y = np.concatenate([np.full(int(n), c) for c, n in enumerate(counts)])
    f_star = rng.normal(loc=0.0, scale=1.0, size=N)
    w_pc, diag_pc = otr.compute_auto_ess_weights(f_star, y, target_ess_ratio=tau, clip_cap=20.0)
    p_pc = w_pc / np.sum(w_pc)
    d_pc = decompose_ess(p_pc, y)
    assert math.isclose(d_pc["E"], d_pc["E_identity"], rel_tol=1e-12)
    assert abs(d_pc["E"] / N - matched_rel) <= 1e-3
    assert math.isclose(d_pc["E_max"] / N, hm_over_am, rel_tol=1e-12)
    for c in range(K):
        assert abs(d_pc["q"][c] - 0.25) <= 1e-8
        assert abs(d_pc["e_y"][c] - tau) <= 1e-3

    # Global Nominal (tau=0.43) is feasible at 8x (0.43 < 0.5854), forces weighted HM of e_y = 0.7345833
    w_gn, diag_gn = otr.compute_global_auto_ess_weights(f_star, y, target_ess_ratio=tau, clip_cap=20.0)
    p_gn = w_gn / np.sum(w_gn)
    d_gn = decompose_ess(p_gn, y)
    assert diag_gn["target_reached"] is True
    assert abs(d_gn["E"] / N - tau) <= 1e-3
    weighted_hm_ey = np.sum(1.0 / counts) / sum(1.0 / (counts[c] * d_gn["e_y"][c]) for c in range(K))
    assert abs(weighted_hm_ey - (tau / hm_over_am)) <= 2e-3

    # Infeasible global target above E_max/N (0.65 > 0.5854) MUST report target_reached=False
    w_inf, diag_inf = otr.compute_global_auto_ess_weights(f_star, y, target_ess_ratio=0.65, clip_cap=20.0)
    assert diag_inf["target_reached"] is False
    assert diag_inf["fallback_reason"] == "upper_bound_clamped"
    p_inf = w_inf / np.sum(w_inf)
    assert ess_from_probs(p_inf) / N <= hm_over_am + 1e-9


def test_tied_and_constant_score_vectors():
    y = np.repeat(np.arange(4), 50)
    f_const = np.zeros(200, dtype=np.float64)
    w_pc, diag_pc = otr.compute_auto_ess_weights(f_const, y, target_ess_ratio=0.43, clip_cap=20.0)
    p_pc = w_pc / np.sum(w_pc)
    assert math.isclose(ess_from_probs(p_pc), 200.0, rel_tol=1e-9)
    for c in range(4):
        assert diag_pc["per_class"][c]["target_reached"] is False
        assert diag_pc["per_class"][c]["fallback_reason"] == "lower_bound_clamped"

    # Tied half-and-half scores: min attainable relative ESS >= 0.50
    f_tied = np.tile(np.array([0.0] * 25 + [5.0] * 25), 4)
    _, diag_tied = otr.compute_auto_ess_weights(f_tied, y, target_ess_ratio=0.30, clip_cap=20.0)
    for c in range(4):
        assert diag_tied["per_class"][c]["ess_pct"] >= 49.9
        assert diag_tied["per_class"][c]["target_reached"] is False


def test_occupancy_bounds_and_monte_carlo():
    rng = np.random.default_rng(777)
    n = 100
    M = 200
    raw = rng.lognormal(mean=0.0, sigma=1.2, size=n)
    p = raw / raw.sum()
    # 40 distinct sources shared across 100 images
    sources = rng.integers(0, 40, size=n)

    u_img = expected_unique_occupancy(p, M)
    u_src = expected_unique_sources(p, sources, M)
    assert 0.0 < u_src <= u_img <= n
    assert u_src <= len(np.unique(sources)) + 1e-9

    # Monte Carlo verification (2,000 simulated epochs)
    n_rep = 2000
    draws = rng.choice(n, size=(n_rep, M), replace=True, p=p)
    mc_img = np.array([len(np.unique(row)) for row in draws], dtype=np.float64)
    mc_src = np.array([len(np.unique(sources[row])) for row in draws], dtype=np.float64)
    se_img = mc_img.std(ddof=1) / math.sqrt(n_rep)
    se_src = mc_src.std(ddof=1) / math.sqrt(n_rep)
    assert abs(mc_img.mean() - u_img) <= 3.5 * se_img
    assert abs(mc_src.mean() - u_src) <= 3.5 * se_src
