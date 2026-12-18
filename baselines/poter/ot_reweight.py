"""
POTER – OT Reweighting Core
============================
Computes per-sample importance weights from class-conditioned optimal transport.

Two public functions
--------------------
compute_ot_potentials  : run Sinkhorn per class, return f* array (shape N_train)
compute_sample_weights : convert f* to training weights (label-balanced, clipped)
"""

import warnings
import numpy as np


def compute_ot_potentials(
    X_train,
    y_train,
    X_val,
    y_val,
    reg_scale: float = 0.03,
    device: str = None,
    max_iter: int = 300,
    stop_thr: float = 1e-6,
) -> np.ndarray:
    """Compute OT dual potentials f* via class-conditioned entropic OT.

    For each class c, solves the regularized OT problem between empirical
    feature distributions P_c (train) and Q_c (val) using scaling-domain
    Sinkhorn iterations. The source dual potential f* is then median-MAD
    normalized per class.

    Args:
        X_train   : (N, d) training features
        y_train   : (N,)   training labels
        X_val     : (M, d) validation features
        y_val     : (M,)   validation labels
        reg_scale : epsilon = reg_scale * mean(C_c) where C_c is the per-class cost matrix
        device    : torch device string; default 'cuda' if available else 'cpu'
        max_iter  : maximum Sinkhorn iterations
        stop_thr  : convergence threshold on log-u change

    Returns:
        f_star : (N,) float64 array of normalized dual potentials
    """
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val   = np.asarray(X_val,   dtype=np.float32)
    y_train = np.asarray(y_train).reshape(-1)
    y_val   = np.asarray(y_val).reshape(-1)

    n_train = len(X_train)
    f_star  = np.zeros(n_train, dtype=np.float64)
    raw_by_class: dict = {}

    for cls in np.unique(y_train):
        idx_t = np.where(y_train == cls)[0]
        idx_v = np.where(y_val   == cls)[0]

        if len(idx_t) == 0:
            continue
        if len(idx_v) == 0:
            warnings.warn(
                f"[POTER] Class {cls} has no validation samples; f* set to 0 for this class."
            )
            continue

        Xt = torch.as_tensor(X_train[idx_t], dtype=torch.float32, device=device)
        Xv = torch.as_tensor(X_val[idx_v],   dtype=torch.float32, device=device)

        C   = torch.cdist(Xt, Xv, p=2).pow(2)   # squared Euclidean cost
        reg = float(C.mean().item() * reg_scale)

        n, m = Xt.shape[0], Xv.shape[0]
        tiny = torch.finfo(torch.float32).tiny
        eps  = 1e-12   # denominator stabiliser
        K = torch.exp(-C / reg)
        a = torch.full((n,), 1.0 / n, dtype=torch.float32, device=device)
        b = torch.full((m,), 1.0 / m, dtype=torch.float32, device=device)
        u = torch.ones(n, dtype=torch.float32, device=device)
        v = torch.ones(m, dtype=torch.float32, device=device)

        for it in range(max_iter):
            u_prev = u
            Kv  = K.mv(v) + eps
            u   = a / Kv
            KTu = K.t().mv(u) + eps
            v   = b / KTu
            if it % 20 == 0 and (u - u_prev).abs().max().item() < stop_thr:
                break

        f_cls = (reg * torch.log(torch.clamp(u, min=tiny))).cpu().numpy().astype(np.float64)
        raw_by_class[int(cls)] = (idx_t, f_cls)

    if not raw_by_class:
        return f_star

    # Per-class median-MAD normalization: each class is centered and scaled
    # independently so within-class rank is preserved and inter-class scales
    # are aligned.
    for cls, (idx_t, f_cls) in raw_by_class.items():
        center = np.median(f_cls)
        scale  = np.median(np.abs(f_cls - center))
        if scale < 1e-12:
            scale = 1.0
        f_star[idx_t] = (f_cls - center) / scale

    # Global shift so minimum is 0.
    f_star -= f_star.min()

    return f_star


def compute_sample_weights(
    f_star: np.ndarray,
    y_train: np.ndarray,
    f_power: float = 0.5,
    clip_cap: float = 10.0,
) -> np.ndarray:
    """Convert OT dual potentials f* to normalized sample importance weights.

    Samples with high f* (high transport cost → likely spurious/noisy) receive
    low weight; bias-conflicting samples with low f* receive high weight.
    Weights are label-balanced so that each class contributes equal total mass.

    Args:
        f_star   : (N,) array of OT dual potentials from compute_ot_potentials
        y_train  : (N,) array of training labels
        f_power  : α parameter controlling reweighting sharpness
                   (τ = median(f* - min(f*)) * α)
        clip_cap : maximum weight value; None to disable clipping

    Returns:
        weights : (N,) float64 array with mean ≈ 1.0
    """
    f_star = np.asarray(f_star, dtype=np.float64).reshape(-1)
    y      = np.asarray(y_train).reshape(-1)
    eps    = 1e-12

    f0  = f_star - np.min(f_star)
    tau = np.median(f0) * f_power
    w   = np.exp(-f0 / (tau + eps))

    labels = np.unique(y)

    # 1. Within-class normalization to avoid label-imbalance dominance
    for cls in labels:
        m = (y == cls)
        w[m] = w[m] / (w[m].mean() + eps)

    # 2. Enforce uniform class mass (each label gets 1/K of total weight)
    total  = w.sum()
    target = total / max(len(labels), 1)
    for cls in labels:
        m = (y == cls)
        w[m] *= target / (w[m].sum() + eps)

    # 3. Global normalization + optional clipping
    w = w / (w.mean() + eps)
    if clip_cap is not None:
        w = np.clip(w, 0.0, float(clip_cap))
        w = w / (w.mean() + eps)

    return w


def _class_weights_from_temp(f_cls: np.ndarray, temp: float, clip_cap: float = 20.0) -> np.ndarray:
    """Compute within-class normalized & clipped POTER weights for temperature `temp` (in MAD units)."""
    eps = 1e-12
    f0 = f_cls - np.min(f_cls)  # non-negative so exp(-f0 / temp) never overflows
    w = np.exp(-f0 / (temp + eps))
    w = w / (w.mean() + eps)
    if clip_cap is not None:
        w = np.clip(w, 0.0, float(clip_cap))
        w = w / (w.mean() + eps)
    return w


def solve_alpha_per_class(
    f_cls: np.ndarray,
    target_ess_ratio: float = 0.43,
    clip_cap: float = 20.0,
    t_min: float = 1e-3,
    t_max: float = 100.0,
) -> tuple:
    """Level-1 Auto-ESS (Adaptive Tempered SMC + chi^2-divergence ball).

    Finds the unique class-wise temperature T_y > 0 (and equivalent POTER
    f_power alpha_y = T_y / median(f_cls - min(f_cls))) such that:
        ESS_y / n_y == target_ess_ratio
        <=> D_{chi^2}(w_bar_y || u_y) == (1 / target_ess_ratio) - 1.

    Returns:
        (temp_y, alpha_equiv_y, w_y)
    """
    from scipy.optimize import brentq

    f_cls = np.asarray(f_cls, dtype=np.float64).reshape(-1)
    n_y = len(f_cls)
    if n_y <= 1 or not (0.0 < target_ess_ratio < 1.0):
        return float(t_max), float(t_max), np.ones(n_y, dtype=np.float64)

    def ess_gap(temp: float) -> float:
        w = _class_weights_from_temp(f_cls, temp, clip_cap=clip_cap)
        ess = (w.sum() ** 2) / ((w ** 2).sum() + 1e-12)
        return (ess / n_y) - target_ess_ratio

    if ess_gap(t_min) >= 0.0:
        t_star = float(t_min)
    elif ess_gap(t_max) <= 0.0:
        t_star = float(t_max)
    else:
        t_star = float(brentq(ess_gap, a=t_min, b=t_max, xtol=1e-6))

    w_y = _class_weights_from_temp(f_cls, t_star, clip_cap=clip_cap)
    med_span = float(np.median(f_cls - np.min(f_cls)))
    alpha_equiv = t_star / max(med_span, 1e-12)
    return t_star, alpha_equiv, w_y


def compute_auto_ess_weights(
    f_star: np.ndarray,
    y_train: np.ndarray,
    target_ess_ratio: float = 0.43,
    clip_cap: float = 20.0,
) -> tuple:
    """Compute Level-1 Per-Class Auto-ESS sample weights with uniform class mass.

    Every class y is calibrated independently onto the same chi^2-divergence
    sphere D_{chi^2}(w_bar_y || u_y) = 1/target_ess_ratio - 1, preventing
    cross-class ESS collapse without manual alpha tuning.

    Returns:
        (weights, diagnostics_dict)
    """
    f_star = np.asarray(f_star, dtype=np.float64).reshape(-1)
    y = np.asarray(y_train).reshape(-1)
    labels = np.unique(y)
    n_total = len(y)
    n_cls = max(len(labels), 1)

    w_all = np.zeros(n_total, dtype=np.float64)
    per_class_diag = {}
    for cls in labels:
        m = (y == cls)
        t_y, a_y, w_y = solve_alpha_per_class(
            f_star[m], target_ess_ratio=target_ess_ratio, clip_cap=clip_cap
        )
        # Uniform class mass: each class receives total weight n_total / n_cls
        w_all[m] = w_y * (n_total / (n_cls * float(m.sum())))
        ess_y = float((w_y.sum() ** 2) / ((w_y ** 2).sum() + 1e-12))
        achieved_tau = ess_y / float(m.sum())
        tol_ok = abs(achieved_tau - float(target_ess_ratio)) <= 1e-3
        fallback_reason = None
        if not tol_ok:
            fallback_reason = (
                "lower_bound_clamped" if achieved_tau > float(target_ess_ratio)
                else "upper_bound_clamped"
            )
        per_class_diag[int(cls)] = {
            "n": int(m.sum()),
            "temp_mad": round(t_y, 5),
            "alpha_equiv": round(a_y, 5),
            "ess": round(ess_y, 2),
            "ess_pct": round(100.0 * achieved_tau, 2),
            "target_reached": bool(tol_ok),
            "fallback_reason": fallback_reason,
            "chi2": round((float(m.sum()) / ess_y) - 1.0, 4),
            "max_w": round(float(w_y.max()), 3),
        }

    w_all = w_all / (w_all.mean() + 1e-12)
    ess_global = float((w_all.sum() ** 2) / ((w_all ** 2).sum() + 1e-12))
    diag = {
        "mode": "auto_ess_l1",
        "target_ess_ratio": float(target_ess_ratio),
        "target_chi2": round((1.0 / target_ess_ratio) - 1.0, 4),
        "clip_cap": float(clip_cap) if clip_cap is not None else None,
        "global_ess": round(ess_global, 2),
        "global_ess_pct": round(100.0 * ess_global / n_total, 2),
        "mean_temp_mad": round(float(np.mean([v["temp_mad"] for v in per_class_diag.values()])), 5),
        "mean_alpha_equiv": round(float(np.mean([v["alpha_equiv"] for v in per_class_diag.values()])), 5),
        "per_class": per_class_diag,
    }
    return w_all, diag


def compute_global_auto_ess_weights(
    f_star: np.ndarray,
    y_train: np.ndarray,
    target_ess_ratio: float = 0.43,
    clip_cap: float = 20.0,
    t_min: float = 1e-3,
    t_max: float = 100.0,
    fixed_temperature: float | None = None,
) -> tuple:
    """Compute Global Auto-ESS sample weights (single shared temperature T_global).

    Uses ONE shared temperature T_global across all classes on per-class shifted
    potentials (holding uniform class mass 1/K and clipping identical to Per-Class
    Auto-ESS), solved via 1D brentq so that Global ESS / N == target_ess_ratio.
    Isolates per-class vs global calibration cleanly for Gate B factorial ablations.
    """
    from scipy.optimize import brentq

    f_star = np.asarray(f_star, dtype=np.float64).reshape(-1)
    y = np.asarray(y_train).reshape(-1)
    labels = np.unique(y)
    n_total = len(y)
    n_cls = max(len(labels), 1)
    eps = 1e-12

    # Per-class shifted potentials (isolates shared vs class-specific temperature)
    f0_by_cls = {}
    masks = {}
    for cls in labels:
        m = (y == cls)
        masks[cls] = m
        fc = f_star[m]
        f0_by_cls[cls] = fc - np.min(fc)

    def weights_from_global_temp(temp: float) -> np.ndarray:
        w_all = np.zeros(n_total, dtype=np.float64)
        for cls in labels:
            m = masks[cls]
            w_c = _class_weights_from_temp(f0_by_cls[cls], temp, clip_cap=clip_cap)
            w_all[m] = w_c * (n_total / (n_cls * float(m.sum())))
        w_all = w_all / (w_all.mean() + eps)
        return w_all

    def global_ess_gap(temp: float) -> float:
        w = weights_from_global_temp(temp)
        ess = (w.sum() ** 2) / ((w ** 2).sum() + eps)
        return (ess / float(n_total)) - float(target_ess_ratio)

    if fixed_temperature is not None:
        if not np.isfinite(fixed_temperature) or fixed_temperature <= 0:
            raise ValueError("The fixed global temperature must be positive and finite")
        t_star = float(fixed_temperature)
    elif n_total <= 1 or not (0.0 < target_ess_ratio < 1.0):
        t_star = float(t_max)
    elif global_ess_gap(t_min) >= 0.0:
        t_star = float(t_min)
    elif global_ess_gap(t_max) <= 0.0:
        t_star = float(t_max)
    else:
        t_star = float(brentq(global_ess_gap, a=t_min, b=t_max, xtol=1e-6))

    w_all = weights_from_global_temp(t_star)
    ess_global = float((w_all.sum() ** 2) / ((w_all ** 2).sum() + eps))
    achieved_glob = ess_global / float(n_total)
    tol_ok = abs(achieved_glob - float(target_ess_ratio)) <= 1e-3
    fallback_reason = None if tol_ok else ("lower_bound_clamped" if achieved_glob > target_ess_ratio else "upper_bound_clamped")

    per_class_diag = {}
    for cls in labels:
        m = masks[cls]
        w_c = w_all[m]
        ess_y = float((w_c.sum() ** 2) / ((w_c ** 2).sum() + eps))
        med_span = float(np.median(f0_by_cls[cls]))
        per_class_diag[int(cls)] = {
            "n": int(m.sum()),
            "temp_mad": round(t_star, 5),
            "alpha_equiv": round(t_star / max(med_span, eps), 5),
            "ess": round(ess_y, 2),
            "ess_pct": round(100.0 * ess_y / float(m.sum()), 2),
            "chi2": round((float(m.sum()) / ess_y) - 1.0, 4),
            "max_w": round(float(w_c.max()), 3),
        }

    diag = {
        "mode": "global_auto_ess",
        "target_ess_ratio": float(target_ess_ratio),
        "target_chi2": round((1.0 / target_ess_ratio) - 1.0, 4),
        "clip_cap": float(clip_cap) if clip_cap is not None else None,
        "shared_temp_mad": round(t_star, 5),
        "global_ess": round(ess_global, 2),
        "global_ess_pct": round(100.0 * achieved_glob, 2),
        "target_reached": bool(tol_ok),
        "fallback_reason": fallback_reason,
        "per_class": per_class_diag,
    }
    if fixed_temperature is not None:
        diag.update(mode="fixed_global_temperature", target_ess_ratio=None,
                    target_chi2=None, target_reached=None, fallback_reason=None)
    return w_all, diag


def _resolve_class_masses(labels: np.ndarray, class_masses=None) -> dict:
    """Resolve prescribed class masses q_y > 0 summing to 1 (default uniform 1/K)."""
    labels = np.asarray(labels)
    k = len(labels)
    if k == 0:
        return {}
    if class_masses is None:
        return {int(c): 1.0 / float(k) for c in labels}
    if isinstance(class_masses, dict):
        q = {int(c): float(class_masses[int(c)]) for c in labels}
    else:
        arr = np.asarray(class_masses, dtype=np.float64).reshape(-1)
        if len(arr) != k:
            raise ValueError(f"Expected {k} class masses, got {len(arr)}")
        q = {int(c): float(v) for c, v in zip(labels, arr)}
    total = sum(q.values())
    if total <= 0.0 or any(v <= 0.0 or not np.isfinite(v) for v in q.values()):
        raise ValueError("All prescribed class masses must be positive and finite")
    return {c: v / total for c, v in q.items()}


def compute_reference_relative_concentration(
    probs: np.ndarray,
    y_train: np.ndarray,
    class_masses=None,
) -> dict:
    """Compute reference-relative concentration C_ref and stratified ESS diagnostics.

    Reference distribution: p0_i = q_{y_i} / n_{y_i}.
    Direct form:      C_ref = 1 / (1 + D_{chi^2}(p || p0)).
    Conditional form: C_ref = 1 / sum_y (q_y / e_y) when class masses match q_y.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(y_train).reshape(-1)
    eps = 1e-15
    p_sum = float(np.sum(p))
    if p_sum <= 0.0 or np.any(p < 0.0):
        raise ValueError("probs must be non-negative with positive sum")
    p = p / p_sum

    labels = np.unique(y)
    q_prescribed = _resolve_class_masses(labels, class_masses=class_masses)
    n_total = len(y)

    p0 = np.zeros(n_total, dtype=np.float64)
    n_by_cls = {}
    q_obs = {}
    e_y = {}
    E_y = {}
    for cls in labels:
        c = int(cls)
        m = (y == cls)
        n_c = int(m.sum())
        n_by_cls[c] = n_c
        p0[m] = q_prescribed[c] / float(n_c)
        q_c = float(np.sum(p[m]))
        q_obs[c] = q_c
        if q_c > 0.0:
            r_c = p[m] / q_c
            E_c = float(1.0 / max(float(np.sum(r_c * r_c)), eps))
            E_y[c] = E_c
            e_y[c] = E_c / float(n_c)
        else:
            E_y[c] = 0.0
            e_y[c] = 0.0

    # Direct Pearson chi-square divergence D_{chi^2}(p || p0) = sum_i p0_i (p_i/p0_i - 1)^2
    d_chi2 = float(np.sum(p0 * ((p / p0) - 1.0) ** 2))
    c_ref_direct = float(1.0 / (1.0 + d_chi2))

    # Conditional formula 1 / sum_y (q_y / e_y) (exact when q_obs == q_prescribed)
    if all(e_y[c] > 0.0 for c in e_y):
        c_ref_cond = float(1.0 / sum(q_prescribed[c] / e_y[c] for c in e_y))
    else:
        c_ref_cond = 0.0

    ess_global = float(1.0 / max(float(np.sum(p * p)), eps))
    ess_max = float(1.0 / sum((q_obs[c] ** 2) / float(n_by_cls[c]) for c in n_by_cls))
    ey_vals = np.array([e_y[int(c)] for c in labels], dtype=np.float64)

    return {
        "n_total": n_total,
        "ess_global": ess_global,
        "ess_conventional_ratio": ess_global / float(n_total),
        "ess_max": ess_max,
        "ess_attainable_ratio": ess_global / ess_max,
        "d_chi2_ref": d_chi2,
        "c_ref_direct": c_ref_direct,
        "c_ref_cond": c_ref_cond,
        "max_class_mass_err": float(max(abs(q_obs[c] - q_prescribed[c]) for c in q_prescribed)),
        "e_y": e_y,
        "E_y": E_y,
        "e_y_min": float(ey_vals.min()),
        "e_y_max": float(ey_vals.max()),
        "e_y_range": float(ey_vals.max() - ey_vals.min()),
        "e_y_std": float(ey_vals.std(ddof=0)),
        "q_prescribed": q_prescribed,
        "q_observed": q_obs,
        "n_by_cls": n_by_cls,
    }


def compute_rcc_weights(
    f_star: np.ndarray,
    y_train: np.ndarray,
    target_c_ref: float = 0.43,
    clip_cap: float = 20.0,
    class_masses=None,
    t_min: float = 1e-3,
    t_max: float = 100.0,
    n_grid: int = 200,
    tol: float = 1e-3,
) -> tuple:
    """Compute Reference-Relative Concentration Calibration (RCC) weights.

    Uses ONE shared temperature T across classes (preserving exact OT scores,
    exact prescribed class masses q_y, and identical within-class clipping)
    targeting:
        C_ref(T) = 1 / (1 + D_{chi^2}(p(T) || p0)) = 1 / sum_y(q_y / e_y(T)) = target_c_ref.

    Because clipping can break strict monotonicity of e_y(T) in extreme regimes,
    the solver brackets roots via a dense log-spaced scan over [t_min, t_max],
    refines via brentq when feasible, and explicitly reports monotonicity,
    feasibility limits, fallback status, and residual.
    """
    from scipy.optimize import brentq, minimize_scalar

    f_star = np.asarray(f_star, dtype=np.float64).reshape(-1)
    y = np.asarray(y_train).reshape(-1)
    labels = np.unique(y)
    n_total = len(y)
    eps = 1e-12
    q_map = _resolve_class_masses(labels, class_masses=class_masses)

    f0_by_cls = {}
    masks = {}
    for cls in labels:
        c = int(cls)
        m = (y == cls)
        masks[c] = m
        fc = f_star[m]
        f0_by_cls[c] = fc - np.min(fc)

    def weights_from_temp(temp: float) -> np.ndarray:
        w_all = np.zeros(n_total, dtype=np.float64)
        for cls in labels:
            c = int(cls)
            m = masks[c]
            w_c = _class_weights_from_temp(f0_by_cls[c], temp, clip_cap=clip_cap)
            # w_c has mean 1 -> sum(w_c) == n_c; scale so class c has exact mass q_c * n_total
            w_all[m] = w_c * (float(n_total) * q_map[c] / float(m.sum()))
        w_all = w_all / (w_all.mean() + eps)
        return w_all

    def c_ref_from_temp(temp: float) -> float:
        denom = 0.0
        for cls in labels:
            c = int(cls)
            w_c = _class_weights_from_temp(f0_by_cls[c], temp, clip_cap=clip_cap)
            n_c = float(len(w_c))
            ess_c = float((w_c.sum() ** 2) / ((w_c ** 2).sum() + eps))
            e_c = ess_c / n_c
            denom += q_map[c] / max(e_c, eps)
        return float(1.0 / denom)

    if n_total <= 1 or not (0.0 < target_c_ref < 1.0):
        t_star = float(t_max)
        c_grid_min, c_grid_max = 1.0, 1.0
        is_monotone = True
        max_neg_step = 0.0
        num_brackets = 0
        fallback_reason = "invalid_target_or_trivial_n"
    else:
        t_grid = np.geomspace(float(t_min), float(t_max), int(max(n_grid, 20)))
        c_grid = np.array([c_ref_from_temp(float(t)) for t in t_grid], dtype=np.float64)
        diffs = np.diff(c_grid)
        max_neg_step = float(min(0.0, float(diffs.min()))) if len(diffs) else 0.0
        is_monotone = bool(max_neg_step >= -1e-9)
        c_grid_min = float(c_grid.min())
        c_grid_max = float(c_grid.max())

        gaps = c_grid - float(target_c_ref)
        brackets = []
        for idx in range(len(t_grid) - 1):
            g0, g1 = float(gaps[idx]), float(gaps[idx + 1])
            if g0 == 0.0:
                brackets.append((float(t_grid[idx]), float(t_grid[idx])))
            elif g0 * g1 < 0.0:
                brackets.append((float(t_grid[idx]), float(t_grid[idx + 1])))
        if float(gaps[-1]) == 0.0:
            brackets.append((float(t_grid[-1]), float(t_grid[-1])))
        num_brackets = len(brackets)

        if brackets:
            # Canonical choice: largest-temperature bracket (smooth/high-T branch if non-monotone)
            lo, hi = brackets[-1]
            if lo == hi:
                t_star = lo
            else:
                t_star = float(
                    brentq(lambda t: c_ref_from_temp(t) - float(target_c_ref), lo, hi, xtol=1e-7)
                )
            fallback_reason = None
        else:
            # Target outside empirical [c_grid_min, c_grid_max] -> minimize |C_ref(T) - target|
            best_idx = int(np.argmin(np.abs(gaps)))
            lo = float(t_grid[max(0, best_idx - 1)])
            hi = float(t_grid[min(len(t_grid) - 1, best_idx + 1)])
            res = minimize_scalar(
                lambda t: abs(c_ref_from_temp(t) - float(target_c_ref)),
                bounds=(lo, hi),
                method="bounded",
                options={"xatol": 1e-7},
            )
            t_star = float(res.x) if res.success else float(t_grid[best_idx])
            achieved_tmp = c_ref_from_temp(t_star)
            fallback_reason = (
                "below_feasible_min" if achieved_tmp > float(target_c_ref) else "above_feasible_max"
            )

    w_all = weights_from_temp(t_star)
    p_all = w_all / float(np.sum(w_all))
    stats = compute_reference_relative_concentration(p_all, y, class_masses=q_map)
    residual = abs(stats["c_ref_direct"] - float(target_c_ref))
    tol_ok = bool(residual <= float(tol))
    if tol_ok:
        fallback_reason = None
    elif fallback_reason is None:
        fallback_reason = (
            "below_feasible_min"
            if stats["c_ref_direct"] > float(target_c_ref)
            else "above_feasible_max"
        )

    per_class_diag = {}
    for cls in labels:
        c = int(cls)
        m = masks[c]
        w_c = w_all[m]
        med_span = float(np.median(f0_by_cls[c]))
        per_class_diag[c] = {
            "n": int(m.sum()),
            "q": round(q_map[c], 6),
            "temp_mad": round(t_star, 5),
            "alpha_equiv": round(t_star / max(med_span, eps), 5),
            "ess": round(stats["E_y"][c], 2),
            "ess_pct": round(100.0 * stats["e_y"][c], 2),
            "chi2": round((1.0 / max(stats["e_y"][c], eps)) - 1.0, 4),
            "max_w": round(float(w_c.max()), 3),
        }

    diag = {
        "mode": "rcc",
        "target_c_ref": float(target_c_ref),
        "target_chi2_ref": round((1.0 / float(target_c_ref)) - 1.0, 4) if target_c_ref > 0 else None,
        "clip_cap": float(clip_cap) if clip_cap is not None else None,
        "shared_temp_mad": round(t_star, 5),
        "c_ref": round(stats["c_ref_direct"], 6),
        "c_ref_cond": round(stats["c_ref_cond"], 6),
        "solver_residual": float(residual),
        "target_reached": tol_ok,
        "fallback_reason": fallback_reason,
        "feasible_c_ref_min": round(c_grid_min, 6),
        "feasible_c_ref_max": round(c_grid_max, 6),
        "is_monotone_on_grid": is_monotone,
        "max_negative_step": float(max_neg_step),
        "num_brackets": int(num_brackets),
        "global_ess": round(stats["ess_global"], 2),
        "global_ess_pct": round(100.0 * stats["ess_conventional_ratio"], 2),
        "attainable_ess_pct": round(100.0 * stats["ess_attainable_ratio"], 2),
        "e_y_min": round(stats["e_y_min"], 6),
        "e_y_max": round(stats["e_y_max"], 6),
        "e_y_std": round(stats["e_y_std"], 6),
        "per_class": per_class_diag,
    }
    return w_all, diag
