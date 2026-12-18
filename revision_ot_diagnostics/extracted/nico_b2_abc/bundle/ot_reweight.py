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
import torch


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
