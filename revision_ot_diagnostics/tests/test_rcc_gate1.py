"""Gate 1 Mathematical & Solver Unit Tests for Reference-Relative Concentration Calibration (RCC).

Verifies all required theoretical properties from Revision Handoff Sections 4-6:
  1. Direct vs conditional identity: C_ref = 1 / (1 + D_{chi^2}(p || p0)) = 1 / sum_y (q_y / e_y).
  2. Upper bound C_ref <= 1 and equality iff p == p0 (e_y == 1 for all y).
  3. Two-class analytical counterexample showing E / E_max depends on n_y via q_y^2 / n_y while C_ref does not.
  4. Strict invariance of C_ref and RCC-selected temperature under class-wise uniform replication.
  5. Exact equivalence with Attainable ESS when aggregation weights coincide (q_y / n_y = const).
  6. Exact equivalence with Per-Class calibration at a common conditional target e_y == tau.
  7. Monotonicity (unclipped vs clipped) and feasibility limits + fallback reporting.
"""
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


def _make_distribution_with_exact_ey(n_y: int, target_ey: float) -> np.ndarray:
    """Construct a probability vector r of length n_y with exact relative ESS == target_ey.

    Uses a two-level distribution: one mass a and (n_y - 1) equal masses b = (1 - a) / (n_y - 1).
    """
    assert 1.0 / n_y < target_ey <= 1.0
    if math.isclose(target_ey, 1.0, abs_tol=1e-12):
        return np.full(n_y, 1.0 / n_y, dtype=np.float64)
    # sum r_i^2 = 1 / (n_y * target_ey) = a^2 + (1 - a)^2 / (n_y - 1)
    # Solve: n_y * a^2 - 2 * a + 1 - (n_y - 1) / (n_y * target_ey) = 0
    # => (a - 1/n_y)^2 = (n_y - 1) / n_y^2 * (1/target_ey - 1)
    delta = math.sqrt(((n_y - 1.0) / (n_y ** 2)) * ((1.0 / target_ey) - 1.0))
    a = (1.0 / n_y) + delta
    b = (1.0 - a) / (n_y - 1.0)
    assert a <= 1.0 + 1e-12 and b >= -1e-12
    r = np.full(n_y, max(b, 0.0), dtype=np.float64)
    r[0] = a
    r /= r.sum()
    return r


def test_c_ref_identity_and_upper_bound():
    rng = np.random.default_rng(42)
    counts = [80, 220, 350, 750]
    q_target = {0: 0.15, 1: 0.25, 2: 0.35, 3: 0.25}
    y = np.concatenate([np.full(n, c) for c, n in enumerate(counts)])

    # Non-uniform distribution with exact prescribed class masses
    p = np.zeros(len(y), dtype=np.float64)
    for c, n in enumerate(counts):
        raw = rng.gamma(shape=0.8 + 0.5 * c, scale=1.0, size=n)
        p[y == c] = q_target[c] * (raw / raw.sum())

    res = otr.compute_reference_relative_concentration(p, y, class_masses=q_target)
    assert res["max_class_mass_err"] <= 1e-12
    assert math.isclose(res["c_ref_direct"], res["c_ref_cond"], rel_tol=1e-12)
    assert 0.0 < res["c_ref_direct"] < 1.0

    # Reference distribution p0 achieves exact upper bound C_ref == 1.0 (D_chi2 == 0)
    p0 = np.zeros(len(y), dtype=np.float64)
    for c, n in enumerate(counts):
        p0[y == c] = q_target[c] / float(n)
    res0 = otr.compute_reference_relative_concentration(p0, y, class_masses=q_target)
    assert math.isclose(res0["d_chi2_ref"], 0.0, abs_tol=1e-14)
    assert math.isclose(res0["c_ref_direct"], 1.0, rel_tol=1e-14)
    assert math.isclose(res0["c_ref_cond"], 1.0, rel_tol=1e-14)
    for c in range(4):
        assert math.isclose(res0["e_y"][c], 1.0, abs_tol=1e-14)


def test_two_class_analytical_counterexample():
    """Formal 2-class counterexample: fixed q=(0.5, 0.5) and e=(0.2, 0.8) across varying n=(n0, n1).

    C_ref stays identically 0.32, while E / E_max swings from 0.2162 to 0.6154.
    """
    q = {0: 0.5, 1: 0.5}
    e_fixed = (0.20, 0.80)
    expected_c_ref = 1.0 / (0.5 / 0.20 + 0.5 / 0.80)  # 0.32

    cases = [
        ((100, 100), 1.0 / (0.5 / 0.20 + 0.5 / 0.80)),     # 0.320000
        ((100, 900), 1.0 / (0.9 / 0.20 + 0.1 / 0.80)),     # 0.216216...
        ((900, 100), 1.0 / (0.1 / 0.20 + 0.9 / 0.80)),     # 0.615385...
    ]
    attainable_vals = []
    for (n0, n1), expected_att in cases:
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        r0 = _make_distribution_with_exact_ey(n0, e_fixed[0])
        r1 = _make_distribution_with_exact_ey(n1, e_fixed[1])
        p = np.concatenate([0.5 * r0, 0.5 * r1])

        res = otr.compute_reference_relative_concentration(p, y, class_masses=q)
        assert math.isclose(res["e_y"][0], e_fixed[0], rel_tol=1e-10)
        assert math.isclose(res["e_y"][1], e_fixed[1], rel_tol=1e-10)
        assert math.isclose(res["c_ref_direct"], expected_c_ref, rel_tol=1e-10)
        assert math.isclose(res["c_ref_cond"], expected_c_ref, rel_tol=1e-10)
        assert math.isclose(res["ess_attainable_ratio"], expected_att, rel_tol=1e-10)
        attainable_vals.append(res["ess_attainable_ratio"])

    # Attainable ESS swings by nearly 3x despite identical q_y and e_y
    assert max(attainable_vals) - min(attainable_vals) > 0.39


def test_classwise_uniform_replication_invariance():
    """Replicating each class y by m_y copies preserves e_y, C_ref, and RCC temperature T*,
    whereas Global Matched (E / E_max) changes both its metric and selected temperature.
    """
    rng = np.random.default_rng(2026)
    base_counts = [100, 100, 100, 100]
    # Deliberately give classes different score dispersions so e_y differs across classes at shared T
    scales = [0.4, 1.0, 2.2, 4.0]
    f_list = [rng.exponential(scale=s, size=n) for n, s in zip(base_counts, scales)]
    y_base = np.concatenate([np.full(n, c, dtype=int) for c, n in enumerate(base_counts)])
    f_base = np.concatenate(f_list)

    # 1) Measure invariance on fixed replicated weights
    w_rcc_base, diag_base = otr.compute_rcc_weights(f_base, y_base, target_c_ref=0.43, clip_cap=20.0)
    assert diag_base["target_reached"] is True
    p_base = w_rcc_base / w_rcc_base.sum()
    stat_base = otr.compute_reference_relative_concentration(p_base, y_base)

    # Replicate classes by unequal factors m_y = [1, 3, 5, 8]
    mults = [1, 3, 5, 8]
    p_rep_parts, y_rep_parts, f_rep_parts = [], [], []
    for c, m_c in enumerate(mults):
        mask = (y_base == c)
        p_rep_parts.append(np.repeat(p_base[mask] / float(m_c), m_c))
        y_rep_parts.append(np.repeat(y_base[mask], m_c))
        f_rep_parts.append(np.repeat(f_base[mask], m_c))
    p_rep = np.concatenate(p_rep_parts)
    y_rep = np.concatenate(y_rep_parts)
    f_rep = np.concatenate(f_rep_parts)

    stat_rep = otr.compute_reference_relative_concentration(p_rep, y_rep)
    for c in range(4):
        assert math.isclose(stat_rep["e_y"][c], stat_base["e_y"][c], rel_tol=1e-12)
    assert math.isclose(stat_rep["c_ref_direct"], stat_base["c_ref_direct"], rel_tol=1e-12)
    # Attainable ESS MUST shift because class e_y differ and m_y are unequal
    assert abs(stat_rep["ess_attainable_ratio"] - stat_base["ess_attainable_ratio"]) > 0.05

    # 2) Solver invariance: RCC selects the EXACT same shared temperature T* on replicated scores
    w_rcc_rep, diag_rep = otr.compute_rcc_weights(f_rep, y_rep, target_c_ref=0.43, clip_cap=20.0)
    assert diag_rep["target_reached"] is True
    assert math.isclose(diag_rep["shared_temp_mad"], diag_base["shared_temp_mad"], rel_tol=1e-5)

    # Contrast: Global Matched selects a DIFFERENT shared temperature T* after replication
    n_rep = np.array([n * m for n, m in zip(base_counts, mults)], dtype=np.float64)
    hm_over_am_rep = (len(n_rep) / np.sum(1.0 / n_rep)) / (np.sum(n_rep) / len(n_rep))
    _, diag_gm_base = otr.compute_global_auto_ess_weights(f_base, y_base, target_ess_ratio=0.43, clip_cap=20.0)
    _, diag_gm_rep = otr.compute_global_auto_ess_weights(
        f_rep, y_rep, target_ess_ratio=0.43 * hm_over_am_rep, clip_cap=20.0
    )
    assert abs(diag_gm_rep["shared_temp_mad"] - diag_gm_base["shared_temp_mad"]) > 0.1


def test_equivalence_conditions_attainable_and_perclass():
    rng = np.random.default_rng(99)

    # Condition A: Balanced class counts with uniform q_y = 1/K => C_ref == E / E_max identically
    counts_bal = [250, 250, 250, 250]
    y_bal = np.concatenate([np.full(n, c, dtype=int) for c, n in enumerate(counts_bal)])
    f_bal = np.concatenate([rng.exponential(scale=0.5 + c, size=n) for c, n in enumerate(counts_bal)])
    w_rcc, d_rcc = otr.compute_rcc_weights(f_bal, y_bal, target_c_ref=0.43, clip_cap=20.0)
    w_gm, d_gm = otr.compute_global_auto_ess_weights(f_bal, y_bal, target_ess_ratio=0.43, clip_cap=20.0)
    assert math.isclose(d_rcc["shared_temp_mad"], d_gm["shared_temp_mad"], rel_tol=1e-4)
    assert np.max(np.abs(w_rcc - w_gm)) < 1e-4

    # Condition B: Unequal counts with proportional q_y = n_y / N => q_y / n_y = const => C_ref == E / E_max
    counts_imb = [125, 375, 500, 1000]
    N = sum(counts_imb)
    q_nat = {c: n / float(N) for c, n in enumerate(counts_imb)}
    y_imb = np.concatenate([np.full(n, c, dtype=int) for c, n in enumerate(counts_imb)])
    f_imb = np.concatenate([rng.exponential(scale=0.5 + c, size=n) for c, n in enumerate(counts_imb)])
    w_nat, _ = otr.compute_rcc_weights(f_imb, y_imb, target_c_ref=0.43, class_masses=q_nat, clip_cap=20.0)
    st_nat = otr.compute_reference_relative_concentration(w_nat / w_nat.sum(), y_imb, class_masses=q_nat)
    assert math.isclose(st_nat["c_ref_direct"], st_nat["ess_attainable_ratio"], rel_tol=1e-12)

    # Condition C: Per-Class calibration at common conditional target e_y == tau => C_ref == E / E_max == tau
    w_pc, _ = otr.compute_auto_ess_weights(f_imb, y_imb, target_ess_ratio=0.43, clip_cap=20.0)
    st_pc = otr.compute_reference_relative_concentration(w_pc / w_pc.sum(), y_imb)
    assert abs(st_pc["c_ref_direct"] - 0.43) <= 1e-3
    assert abs(st_pc["ess_attainable_ratio"] - 0.43) <= 1e-3


def test_monotonicity_clipping_and_feasibility_fallback():
    rng = np.random.default_rng(7)
    counts = [125, 375, 500, 1000]
    y = np.concatenate([np.full(n, c, dtype=int) for c, n in enumerate(counts)])
    f_star = rng.lognormal(mean=0.0, sigma=1.1, size=len(y))

    # 1) Unclipped C_ref(T) is monotone non-decreasing on log-grid
    _, d_unclipped = otr.compute_rcc_weights(f_star, y, target_c_ref=0.43, clip_cap=None)
    assert d_unclipped["is_monotone_on_grid"] is True
    assert d_unclipped["target_reached"] is True
    assert d_unclipped["solver_residual"] < 1e-5

    # 2) Clipped feasibility limits: constant scores force C_ref == 1.0 -> target 0.43 infeasible
    f_const = np.zeros(len(y), dtype=np.float64)
    _, d_const = otr.compute_rcc_weights(f_const, y, target_c_ref=0.43, clip_cap=20.0)
    assert d_const["target_reached"] is False
    assert d_const["fallback_reason"] == "below_feasible_min"
    assert math.isclose(d_const["c_ref"], 1.0, abs_tol=1e-9)

    # 3) Clipped non-monotonicity stress case: sharp bimodal scores with tight clip_cap
    # Construct 100 samples: 1 at 0.0, 2 at 0.02, 97 at 5.0; clip_cap = 10.0.
    # At tiny T, sample 0 hits cap alone; at intermediate T, samples 0..2 all hit cap -> higher e_y;
    # check solver still finds exact root or reports monotonicity accurately without crashing.
    f_edge = np.concatenate([np.array([0.0, 0.02, 0.02]), np.full(97, 5.0)])
    y_edge = np.zeros(100, dtype=int)
    w_edge, d_edge = otr.compute_rcc_weights(f_edge, y_edge, target_c_ref=0.15, clip_cap=10.0, t_min=1e-4, t_max=50.0)
    assert np.all(np.isfinite(w_edge)) and np.all(w_edge >= 0.0)
    assert d_edge["feasible_c_ref_min"] <= d_edge["c_ref"] <= d_edge["feasible_c_ref_max"] + 1e-6
    assert d_edge["target_reached"] is True
    assert d_edge["solver_residual"] < 1e-4

    # 4) Infeasible low target below algebraic floor K/N = 4/2000 = 0.002 reports fallback cleanly
    _, d_low = otr.compute_rcc_weights(f_star, y, target_c_ref=0.001, clip_cap=20.0, t_min=1e-3, t_max=100.0)
    assert d_low["target_reached"] is False
    assert d_low["fallback_reason"] == "below_feasible_min"
    assert d_low["c_ref"] >= (4.0 / len(y)) - 1e-9

    # 5) Infeasible high target above empirical t_max ceiling reports fallback cleanly
    _, d_high = otr.compute_rcc_weights(f_star, y, target_c_ref=0.999999, clip_cap=20.0, t_min=1e-3, t_max=1.0)
    assert d_high["target_reached"] is False
    assert d_high["fallback_reason"] == "above_feasible_max"
    assert d_high["solver_residual"] > 1e-3
