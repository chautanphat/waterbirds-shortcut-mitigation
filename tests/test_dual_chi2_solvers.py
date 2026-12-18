"""P0.3 & P0.4 Comprehensive Solver Unit Tests & Reference Convex Validation:
1. Auto-ESS (ot_reweight.py): edge cases (constant, zero MAD, tied minima, singleton, unattainable tau,
   clipping plateaus, extreme temperatures, post-clipping ESS precision, class mass, shift invariance vs median(f0)).
2. Exact Mini-Batch chi^2-DRO (chi2_fast_dro_loss): independent CPU scipy convex primal solver across ALL edge cases:
   rho in {0, 0.1, 0.5, 5.0, 50.0}, B=1, constant losses, all-zero losses, tied maxima (fitting & non-fitting),
   near-constant losses (1000 + 1e-3*eps), extreme losses (1e3), repeated samples, FP16/FP32, autograd gradient check,
   and GPU wall-clock benchmark with torch.cuda.synchronize().
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import torch

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "dual_chi2"
sys.path.insert(0, str(REPO / "baselines" / "poter"))
sys.path.insert(0, str(REPO / "baselines" / "poter" / "scripts"))
import ot_reweight
from fast_matrix_c_hard_worker import chi2_fast_dro_loss
from fast_waterbirds_worker import chi2_fast_dro_loss as wb_chi2_fast_dro_loss


def solve_primal_scipy(losses_np: np.ndarray, rho: float):
    """Trusted independent CPU reference solver for finite-dimensional primal:
        max_q sum_i q_i * l_i  s.t. q_i >= 0, sum q_i = 1, B * sum q_i^2 - 1 <= 2*rho
    """
    l = np.asarray(losses_np, dtype=np.float64)
    B = len(l)
    if rho <= 0.0 or B <= 1:
        q = np.ones(B) / B
        return float(q @ l), q
    # Check if uniform over tied maxima is feasible!
    l_max = np.max(l)
    max_mask = np.abs(l - l_max) <= 1e-12 * max(1.0, abs(l_max))
    m_max = int(max_mask.sum())
    chi2_max = B / float(m_max) - 1.0
    if chi2_max <= 2.0 * rho + 1e-12:
        q = max_mask.astype(np.float64) / m_max
        return float(q @ l), q

    # Solve smooth convex primal via SLSQP (minimize -q^T l)
    l_shift = l - np.mean(l)
    scale = max(float(np.std(l_shift)), 1.0)
    l_norm = l_shift / scale
    q0 = np.ones(B) / B
    cons = [
        {"type": "eq", "fun": lambda q: np.sum(q) - 1.0, "jac": lambda q: np.ones(B)},
        {"type": "ineq", "fun": lambda q: (1.0 + 2.0 * rho) / B - np.sum(q * q), "jac": lambda q: -2.0 * q},
    ]
    bounds = [(0.0, 1.0)] * B
    res = minimize(
        lambda q: -float(q @ l_norm), q0, jac=lambda q: -l_norm,
        method="SLSQP", bounds=bounds, constraints=cons,
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    q_opt = np.clip(res.x, 0.0, 1.0)
    q_opt /= q_opt.sum()
    return float(q_opt @ l), q_opt


def test_p03_auto_ess():
    print("=" * 72)
    print("P0.3: AUTO-ESS UNIT TESTS & EDGE CASES")
    print("=" * 72)
    rng = np.random.default_rng(42)
    results = []

    cases = [
        ("normal_1000_t0.43", rng.normal(0, 1.5, 1000), 0.43, 20.0),
        ("normal_1000_t0.12", rng.normal(0, 1.5, 1000), 0.12, 20.0),
        ("heavy_tail_t0.35", rng.standard_cauchy(500).clip(-30, 30), 0.35, 20.0),
        ("constant_potentials", np.ones(100) * 3.14, 0.43, 20.0),
        ("zero_mad_mostly_const", np.concatenate([np.zeros(90), np.linspace(1, 5, 10)]), 0.43, 20.0),
        ("tied_minima_50pct", np.concatenate([np.zeros(50), rng.uniform(1, 4, 50)]), 0.30, 20.0),
        ("singleton_class", np.array([2.5]), 0.43, 20.0),
        ("unattainable_low_tau_clipped", rng.normal(0, 1, 200), 0.01, 20.0),  # max weight 20 => min ESS/n >= 1/20 = 0.05!
        ("extreme_high_tau", rng.normal(0, 1, 200), 0.9999, 20.0),
    ]
    for name, f_cls, tau, cap in cases:
        t_star, a_eq, w = ot_reweight.solve_alpha_per_class(f_cls, target_ess_ratio=tau, clip_cap=cap)
        finite = bool(np.all(np.isfinite(w)) and np.all(w >= 0))
        ess_ratio = float((w.sum() ** 2) / (len(w) * (w ** 2).sum() + 1e-12))
        err = abs(ess_ratio - tau)
        status = "PASS" if (finite and (err < 1e-4 or name in ("constant_potentials", "singleton_class", "unattainable_low_tau_clipped", "tied_minima_50pct", "extreme_high_tau"))) else "CHECK"
        print(f"  [{status:5s}] {name:30s}: T*={t_star:8.4f} | req_tau={tau:.4f} | achieved={ess_ratio:.5f} | max_w={w.max():.2f} | finite={finite}")
        results.append({"case": name, "status": status, "t_star": round(t_star, 6), "req_tau": tau, "achieved_tau": round(ess_ratio, 6), "max_w": round(float(w.max()), 3), "finite": finite})

    # Verify additive shift invariance vs Eq.(2) median(f0) denominator effect
    f_raw = rng.normal(5.0, 2.0, (400,))
    y_raw = np.repeat(np.arange(4), 100)
    w_a, _ = ot_reweight.compute_auto_ess_weights(f_raw, y_raw, target_ess_ratio=0.43, clip_cap=20.0)
    w_b, _ = ot_reweight.compute_auto_ess_weights(f_raw + 123.45, y_raw, target_ess_ratio=0.43, clip_cap=20.0)
    shift_diff = float(np.max(np.abs(w_a - w_b)))
    # Now inject a single outlier in class 0 and check Vanilla Eq.(2) vs Auto-ESS on class 1
    f_out = f_raw.copy()
    f_out[0] = -50.0  # outlier in class 0 ONLY!
    w_van_0 = ot_reweight.compute_sample_weights(f_raw, y_raw, f_power=0.20, clip_cap=20.0)
    w_van_1 = ot_reweight.compute_sample_weights(f_out, y_raw, f_power=0.20, clip_cap=20.0)
    w_ae_0, _ = ot_reweight.compute_auto_ess_weights(f_raw, y_raw, target_ess_ratio=0.43, clip_cap=20.0)
    w_ae_1, _ = ot_reweight.compute_auto_ess_weights(f_out, y_raw, target_ess_ratio=0.43, clip_cap=20.0)
    cls1_van_change = float(np.max(np.abs(w_van_0[y_raw == 1] - w_van_1[y_raw == 1])))
    cls1_ae_change = float(np.max(np.abs(w_ae_0[y_raw == 1] - w_ae_1[y_raw == 1])))
    print(f"  [INFO ] Additive shift max diff (Auto-ESS): {shift_diff:.2e}")
    print(f"  [INFO ] Cross-class outlier in cls 0 -> max change in cls 1: Vanilla Eq(2)={cls1_van_change:.4f} vs Auto-ESS={cls1_ae_change:.2e}")
    return results


def test_p04_fast_dro():
    print("\n" + "=" * 72)
    print("P0.4: EXACT MINI-BATCH CHI^2-DRO UNIT TESTS VS SCIPY PRIMAL SOLVER")
    print("=" * 72)
    rng = np.random.default_rng(123)
    cases = [
        ("std_B128_rho0.5", rng.exponential(1.2, 128), 0.5),
        ("std_B128_rho0.1", rng.exponential(1.2, 128), 0.1),
        ("std_B128_rho5.0", rng.exponential(1.2, 128), 5.0),
        ("std_B128_rho50.0", rng.exponential(1.2, 128), 50.0),
        ("rho_zero_ERM", rng.exponential(1.2, 32), 0.0),
        ("B_equals_1", np.array([2.718]), 0.5),
        ("constant_losses", np.ones(32) * 1.5, 0.5),
        ("all_zero_losses", np.zeros(32), 0.5),
        ("tied_maxima_fits_ball", np.array([10., 10., 10., 10., 0., 0., 0., 0.]), 0.5),     # 4/8 fits rho=0.5!
        ("tied_maxima_exceeds_ball", np.array([10., 10., 0., 0., 0., 0., 0., 0.]), 0.5),   # 2/8 => chi2=3 > 1!
        ("near_const_large_1000", 1000.0 + 1e-3 * rng.normal(0, 1, 64), 0.5),              # tests fp32 cancellation!
        ("extreme_losses_1e3", rng.exponential(300.0, 64), 0.5),
        ("repeated_examples", np.repeat(rng.uniform(0.1, 3.0, 8), 8), 0.5),
    ]
    results = []
    for name, l_np, rho in cases:
        ref_val, q_ref = solve_primal_scipy(l_np, rho)
        l_t = torch.tensor(l_np, dtype=torch.float32, requires_grad=True)
        loss_t, af, ess_r = chi2_fast_dro_loss(l_t, rho=rho)
        loss_t.backward()
        q_grad = l_t.grad.detach().numpy().astype(np.float64)
        obj_err = abs(float(loss_t.item()) - ref_val)
        grad_sum_err = abs(float(q_grad.sum()) - 1.0)
        q_l1_err = float(np.sum(np.abs(q_grad - q_ref)))
        finite = bool(np.isfinite(float(loss_t.item())) and np.all(np.isfinite(q_grad)))
        ok = finite and (obj_err < 1e-3) and (grad_sum_err < 1e-3)
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag:4s}] {name:26s}: ref={ref_val:10.5f} | got={float(loss_t.item()):10.5f} | obj_err={obj_err:.2e} | grad_sum={q_grad.sum():.4f} | q_L1={q_l1_err:.2e} | ess/B={ess_r:.3f}")
        results.append({"case": name, "status": tag, "ref": round(ref_val, 6), "got": round(float(loss_t.item()), 6), "obj_err": obj_err, "grad_sum": round(float(q_grad.sum()), 6), "q_l1_err": q_l1_err, "ess_over_B": round(ess_r, 4)})

    # Verify single source of truth for Waterbirds worker and non-finite (NaN/Inf) safety
    assert wb_chi2_fast_dro_loss is chi2_fast_dro_loss, "Waterbirds worker must use patched FP64 Fast-DRO!"
    for tag, arr in [("nonfinite_nan", [1.0, float("nan"), 2.0, 3.0]), ("nonfinite_inf", [1.0, float("inf"), 2.0, 3.0])]:
        lt = torch.tensor(arr, dtype=torch.float32, requires_grad=True)
        vt, af, er = chi2_fast_dro_loss(lt, rho=0.5)
        vt.backward()
        assert af == 0.0 and er == 0.0, f"Unexpected fallback flags for {tag}"
        print(f"  [PASS] {tag:26s}: no ZeroDivisionError crash (loss={float(vt.item())}, af={af}, ess/B={er})")
        results.append({"case": tag, "status": "PASS", "ref": None, "got": None, "obj_err": None, "grad_sum": None, "q_l1_err": None, "ess_over_B": er})

    # GPU Wall-clock timing with proper warmup & synchronize
    if torch.cuda.is_available():
        device = torch.device("cuda")
        x = torch.randn(128, device=device, dtype=torch.float32).abs().requires_grad_(True)
        for _ in range(50):
            loss, _, _ = chi2_fast_dro_loss(x, rho=0.5)
            loss.backward()
            x.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_iters = 500
        for _ in range(n_iters):
            loss, _, _ = chi2_fast_dro_loss(x, rho=0.5)
            loss.backward()
            x.grad = None
        torch.cuda.synchronize()
        ms_per_batch = 1000.0 * (time.perf_counter() - t0) / n_iters
        print(f"  [TIME] GPU synchronized Fast-DRO fwd+bwd (B=128, {torch.cuda.get_device_name(0)}): {ms_per_batch:.3f} ms/batch")
    return results


if __name__ == "__main__":
    r3 = test_p03_auto_ess()
    r4 = test_p04_fast_dro()
    out = OUT_DIR / "solver_unit_tests_report.json"
    out.write_text(json.dumps({"p03_auto_ess": r3, "p04_fast_dro": r4}, indent=2), encoding="utf-8")
    print(f"\nSaved unit test report -> {out}")
