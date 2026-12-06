"""Matrix C validation, constrained integer allocation, group-role checks, and reporting.

Non-negotiable rules:
- NEVER invent, infer, or fill missing Matrix C weights or group roles.
- Validate all 32 numeric weights (4 rows x 8 cols) and row-sum tolerance 1e-6.
- Allocate exactly 1,800 train composites per foreground class with >= 60 per cell,
  minimizing deviation from 1800 * C[y, b], and report any floor clamping deviation.
- Validate all 32 explicit group roles in {bias_aligned, bias_conflicting, neutral},
  ensuring every foreground class has >= 1 bias_conflicting group.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .config import (
    ALLOWED_GROUP_ROLES,
    BACKGROUND_CLASSES,
    EXPECTED_TEST_PER_GROUP,
    EXPECTED_TRAIN_MIN_PER_GROUP,
    EXPECTED_TRAIN_PER_CLASS,
    EXPECTED_VAL_PER_GROUP,
    FOREGROUND_CLASSES,
    NUM_BACKGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    group_id_from_yp,
    load_yaml,
)


class MatrixCValidationError(ValueError):
    """Raised when Matrix C weights or group roles are missing, malformed, or invalid."""


@dataclass(frozen=True)
class MatrixCResult:
    weights: np.ndarray  # shape (4, 8), float64
    roles: Dict[int, str]  # group_id 0..31 -> role
    train_counts: np.ndarray  # shape (4, 8), int64
    val_counts: np.ndarray  # shape (4, 8), int64 (all 60)
    test_counts: np.ndarray  # shape (4, 8), int64 (all 90)
    cell_report: List[Dict[str, Any]]
    row_summary: List[Dict[str, Any]]
    many_to_many_report: Dict[str, Any]
    floor_clamped_cells: List[int]
    reference_config: Dict[str, Any]


def _extract_row_mapping(
    table: Any, fg_name: str, field_label: str
) -> List[Any]:
    if not isinstance(table, Mapping) or fg_name not in table:
        raise MatrixCValidationError(
            f"Missing foreground class '{fg_name}' in Matrix C '{field_label}'."
        )
    row = table[fg_name]
    if isinstance(row, Mapping):
        missing = [bg for bg in BACKGROUND_CLASSES if bg not in row]
        if missing:
            raise MatrixCValidationError(
                f"Missing background keys in '{field_label}.{fg_name}': {missing}"
            )
        extra = [k for k in row.keys() if k not in BACKGROUND_CLASSES]
        if extra:
            raise MatrixCValidationError(
                f"Unexpected background keys in '{field_label}.{fg_name}': {extra}"
            )
        return [row[bg] for bg in BACKGROUND_CLASSES]
    if isinstance(row, (list, tuple)):
        if len(row) != NUM_BACKGROUND_CLASSES:
            raise MatrixCValidationError(
                f"Row '{field_label}.{fg_name}' must have {NUM_BACKGROUND_CLASSES} entries, "
                f"got {len(row)}."
            )
        return list(row)
    raise MatrixCValidationError(
        f"Row '{field_label}.{fg_name}' must be a mapping or 8-element list."
    )


def allocate_row_constrained(
    weights_row: Sequence[float],
    row_total: int = EXPECTED_TRAIN_PER_CLASS,
    min_per_cell: int = EXPECTED_TRAIN_MIN_PER_GROUP,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate integer counts summing to `row_total` with every cell >= `min_per_cell`.

    Solves the exact Euclidean projection onto the lower-bounded simplex:
        min  sum_b (x_b - ideal_b)^2
        s.t. x_b >= min_per_cell,  sum_b x_b = row_total
    via piecewise-linear water-filling x_b(lam) = max(min_per_cell, ideal_b - lam),
    then applies deterministic largest-remainder integer rounding preserving the floor.

    Returns:
        counts (int64, shape (8,)), ideal (float64, shape (8,)), projected (float64, shape (8,))
    """
    w = np.asarray(weights_row, dtype=np.float64)
    k = len(w)
    if row_total < k * min_per_cell:
        raise MatrixCValidationError(
            f"Infeasible allocation: row_total={row_total} < {k} * min_per_cell={k * min_per_cell}"
        )

    ideal = w * float(row_total)

    # Exact piecewise-linear solve for lam such that sum(max(min_per_cell, ideal - lam)) == row_total
    # If all ideal >= min_per_cell, lam = 0 exactly.
    if np.all(ideal >= min_per_cell - 1e-12):
        projected = ideal.copy()
    else:
        # Sort descending; find active set {0..m-1} above floor
        order = np.argsort(-ideal)
        sorted_ideal = ideal[order]
        lam = 0.0
        for m in range(k, 0, -1):
            # If first m items are strictly above floor and remaining (k - m) are clamped at floor:
            # sum_{i<m} (sorted_ideal[i] - lam) + (k - m) * min_per_cell = row_total
            # => lam = (sum(sorted_ideal[:m]) + (k - m) * min_per_cell - row_total) / m
            cand_lam = (float(sorted_ideal[:m].sum()) + (k - m) * min_per_cell - row_total) / m
            above_ok = (sorted_ideal[m - 1] - cand_lam) >= min_per_cell - 1e-12
            below_ok = (m == k) or ((sorted_ideal[m] - cand_lam) <= min_per_cell + 1e-12)
            if above_ok and below_ok:
                lam = cand_lam
                break
        projected = np.maximum(float(min_per_cell), ideal - lam)
        # Re-normalize tiny floating residual onto non-clamped entries
        residual = float(row_total) - float(projected.sum())
        free_mask = projected > min_per_cell + 1e-9
        if abs(residual) > 1e-12 and np.any(free_mask):
            projected[free_mask] += residual / int(free_mask.sum())

    # Deterministic largest-remainder integer rounding preserving >= min_per_cell
    floors = np.maximum(min_per_cell, np.floor(projected + 1e-12).astype(np.int64))
    remainder = int(row_total) - int(floors.sum())
    counts = floors.copy()
    if remainder > 0:
        fracs = projected - floors
        # Deterministic tie-break by smaller index (col 0..7)
        order = sorted(range(k), key=lambda i: (-float(fracs[i]), i))
        for idx in order[:remainder]:
            counts[idx] += 1
    elif remainder < 0:
        # Can only happen due to numeric tolerance when clamping; decrement cells strictly > floor
        excess = -remainder
        fracs = projected - floors
        candidates = [i for i in range(k) if counts[i] > min_per_cell]
        order = sorted(candidates, key=lambda i: (float(fracs[i]), -i))
        for idx in order[:excess]:
            counts[idx] -= 1

    if int(counts.sum()) != int(row_total) or int(counts.min()) < int(min_per_cell):
        raise RuntimeError(
            f"Internal allocation invariant failure: sum={counts.sum()}, min={counts.min()}"
        )
    return counts, ideal, projected


def load_roles_csv(path: Path | str) -> Dict[int, str]:
    """Load explicit group roles from specs/reference_group_roles.csv."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Group roles CSV not found: {p}")
    roles: Dict[int, str] = {}
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = int(row["group_id"])
            y = int(row["y"])
            place = int(row["place"])
            if group_id_from_yp(y, place) != gid:
                raise MatrixCValidationError(
                    f"Inconsistent group_id={gid} for y={y}, place={place} in {p}"
                )
            role = (row.get("role") or "").strip()
            if not role:
                raise MatrixCValidationError(
                    f"Missing role for group_id={gid} ({row.get('foreground_class')}/"
                    f"{row.get('background_class')}) in {p}. Do not infer roles."
                )
            if role not in ALLOWED_GROUP_ROLES:
                raise MatrixCValidationError(
                    f"Invalid role '{role}' for group_id={gid}; allowed: {ALLOWED_GROUP_ROLES}"
                )
            roles[gid] = role
    if set(roles.keys()) != set(range(32)):
        missing = sorted(set(range(32)) - set(roles.keys()))
        raise MatrixCValidationError(f"Missing group_ids in {p}: {missing}")
    return roles


def validate_and_allocate_matrix_c(
    matrix_cfg: Mapping[str, Any],
    roles_csv_path: Optional[Path | str] = None,
    require_aligned_per_class: bool = True,
) -> MatrixCResult:
    """Validate Matrix C weights and explicit group roles, and compute train allocation.

    Refuses to proceed if ANY weight or role is null/missing/invalid.
    """
    tol = float(matrix_cfg.get("row_sum_tolerance", 1e-6))
    train_per_class = int(matrix_cfg.get("train_images_per_foreground_class", EXPECTED_TRAIN_PER_CLASS))
    min_per_group = int(matrix_cfg.get("min_train_per_group", EXPECTED_TRAIN_MIN_PER_GROUP))

    if train_per_class != EXPECTED_TRAIN_PER_CLASS:
        raise MatrixCValidationError(
            f"train_images_per_foreground_class must be {EXPECTED_TRAIN_PER_CLASS}, got {train_per_class}"
        )
    if min_per_group != EXPECTED_TRAIN_MIN_PER_GROUP:
        raise MatrixCValidationError(
            f"min_train_per_group must be {EXPECTED_TRAIN_MIN_PER_GROUP}, got {min_per_group}"
        )

    weights_table = matrix_cfg.get("weights")
    roles_table = matrix_cfg.get("group_roles")

    weights = np.zeros((NUM_FOREGROUND_CLASSES, NUM_BACKGROUND_CLASSES), dtype=np.float64)
    missing_weight_cells: List[str] = []

    for y, fg_name in enumerate(FOREGROUND_CLASSES):
        row_vals = _extract_row_mapping(weights_table, fg_name, "weights")
        for b, bg_name in enumerate(BACKGROUND_CLASSES):
            val = row_vals[b]
            if val is None or (isinstance(val, str) and not val.strip()):
                missing_weight_cells.append(f"{fg_name}/{bg_name} (group {group_id_from_yp(y, b)})")
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise MatrixCValidationError(
                    f"Non-numeric weight at {fg_name}/{bg_name}: {val!r}"
                ) from exc
            if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
                raise MatrixCValidationError(
                    f"Weight out of [0, 1] at {fg_name}/{bg_name}: {fval}"
                )
            weights[y, b] = fval

    if missing_weight_cells:
        raise MatrixCValidationError(
            f"Matrix C has {len(missing_weight_cells)} unfilled/null weight(s). "
            f"Supply all 32 weights explicitly (first missing: {missing_weight_cells[:5]})."
        )

    for y, fg_name in enumerate(FOREGROUND_CLASSES):
        row_sum = float(weights[y].sum())
        if abs(row_sum - 1.0) > tol:
            raise MatrixCValidationError(
                f"Matrix C row '{fg_name}' sums to {row_sum:.8f}, outside 1.0 +/- {tol}."
            )

    # Validate explicit group roles (from YAML, optionally cross-checked against roles CSV)
    roles: Dict[int, str] = {}
    missing_role_cells: List[str] = []
    if roles_table is not None:
        for y, fg_name in enumerate(FOREGROUND_CLASSES):
            row_roles = _extract_row_mapping(roles_table, fg_name, "group_roles")
            for b, bg_name in enumerate(BACKGROUND_CLASSES):
                gid = group_id_from_yp(y, b)
                raw_role = row_roles[b]
                if raw_role is None or (isinstance(raw_role, str) and not raw_role.strip()):
                    missing_role_cells.append(f"{fg_name}/{bg_name} (group {gid})")
                    continue
                role = str(raw_role).strip()
                if role not in ALLOWED_GROUP_ROLES:
                    raise MatrixCValidationError(
                        f"Invalid role '{role}' at {fg_name}/{bg_name}; allowed: {ALLOWED_GROUP_ROLES}"
                    )
                roles[gid] = role

    if missing_role_cells:
        if roles_csv_path is not None and Path(roles_csv_path).is_file():
            # Allow user to fill roles via specs/reference_group_roles.csv if YAML roles are null
            roles = load_roles_csv(roles_csv_path)
        else:
            raise MatrixCValidationError(
                f"Matrix C has {len(missing_role_cells)} unfilled/null group role(s). "
                f"Supply all 32 explicit roles (first missing: {missing_role_cells[:5]})."
            )
    elif roles_csv_path is not None and Path(roles_csv_path).is_file():
        # If both YAML and CSV are filled, ensure they do not conflict
        try:
            csv_roles = load_roles_csv(roles_csv_path)
        except MatrixCValidationError:
            csv_roles = None
        if csv_roles is not None and csv_roles != roles:
            diffs = [g for g in range(32) if csv_roles[g] != roles[g]]
            raise MatrixCValidationError(
                f"Conflict between matrix_c.yaml group_roles and {roles_csv_path} on groups {diffs}."
            )

    # Role structural gates (Section 2.2)
    for y, fg_name in enumerate(FOREGROUND_CLASSES):
        row_roles_set = [roles[group_id_from_yp(y, b)] for b in range(NUM_BACKGROUND_CLASSES)]
        if "bias_conflicting" not in row_roles_set:
            raise MatrixCValidationError(
                f"Foreground class '{fg_name}' has zero 'bias_conflicting' groups. "
                "Each class must have at least one bias_conflicting group for POTER Ref."
            )
        if require_aligned_per_class and "bias_aligned" not in row_roles_set:
            raise MatrixCValidationError(
                f"Foreground class '{fg_name}' has zero 'bias_aligned' groups. "
                "Each class must have at least one bias_aligned group."
            )

    # Constrained integer allocation per row
    train_counts = np.zeros((NUM_FOREGROUND_CLASSES, NUM_BACKGROUND_CLASSES), dtype=np.int64)
    val_counts = np.full((NUM_FOREGROUND_CLASSES, NUM_BACKGROUND_CLASSES), EXPECTED_VAL_PER_GROUP, dtype=np.int64)
    test_counts = np.full((NUM_FOREGROUND_CLASSES, NUM_BACKGROUND_CLASSES), EXPECTED_TEST_PER_GROUP, dtype=np.int64)

    cell_report: List[Dict[str, Any]] = []
    row_summary: List[Dict[str, Any]] = []
    floor_clamped_cells: List[int] = []

    for y, fg_name in enumerate(FOREGROUND_CLASSES):
        counts_row, ideal_row, proj_row = allocate_row_constrained(
            weights[y], row_total=train_per_class, min_per_cell=min_per_group
        )
        train_counts[y] = counts_row
        realized_props = counts_row / float(train_per_class)
        tv_dist = 0.5 * float(np.abs(realized_props - weights[y]).sum())
        max_abs_w_dev = float(np.abs(realized_props - weights[y]).max())
        max_abs_c_dev = float(np.abs(counts_row - ideal_row).max())
        row_clamped = []

        for b, bg_name in enumerate(BACKGROUND_CLASSES):
            gid = group_id_from_yp(y, b)
            clamped = bool(ideal_row[b] < min_per_group - 1e-9)
            if clamped:
                floor_clamped_cells.append(gid)
                row_clamped.append(gid)
            cell_report.append(
                {
                    "group_id": gid,
                    "y": y,
                    "foreground_class": fg_name,
                    "place": b,
                    "background_class": bg_name,
                    "role": roles[gid],
                    "requested_weight": round(float(weights[y, b]), 8),
                    "ideal_train_count": round(float(ideal_row[b]), 4),
                    "projected_train_count": round(float(proj_row[b]), 4),
                    "realized_train_count": int(counts_row[b]),
                    "realized_proportion": round(float(realized_props[b]), 8),
                    "weight_deviation": round(float(realized_props[b] - weights[y, b]), 8),
                    "abs_weight_deviation": round(abs(float(realized_props[b] - weights[y, b])), 8),
                    "count_deviation": round(float(counts_row[b] - ideal_row[b]), 4),
                    "floor_clamped": clamped,
                    "val_target_count": EXPECTED_VAL_PER_GROUP,
                    "test_target_count": EXPECTED_TEST_PER_GROUP,
                }
            )

        row_summary.append(
            {
                "y": y,
                "foreground_class": fg_name,
                "weight_sum": round(float(weights[y].sum()), 8),
                "train_total": int(counts_row.sum()),
                "min_cell_count": int(counts_row.min()),
                "max_cell_count": int(counts_row.max()),
                "total_variation_distance": round(tv_dist, 6),
                "max_abs_weight_deviation": round(max_abs_w_dev, 6),
                "max_abs_count_deviation": round(max_abs_c_dev, 4),
                "floor_clamped_groups": row_clamped,
                "floor_materially_altered_distribution": bool(max_abs_c_dev > 1.0),
            }
        )

    # Many-to-many structural sanity report (Section 3)
    per_class_roles: Dict[str, Dict[str, int]] = {}
    for y, fg_name in enumerate(FOREGROUND_CLASSES):
        counts_r = {r: 0 for r in ALLOWED_GROUP_ROLES}
        for b in range(NUM_BACKGROUND_CLASSES):
            counts_r[roles[group_id_from_yp(y, b)]] += 1
        per_class_roles[fg_name] = counts_r

    aligned_fgs_per_bg: Dict[str, List[str]] = {}
    conflicting_fgs_per_bg: Dict[str, List[str]] = {}
    for b, bg_name in enumerate(BACKGROUND_CLASSES):
        aligned_fgs_per_bg[bg_name] = [
            FOREGROUND_CLASSES[y]
            for y in range(NUM_FOREGROUND_CLASSES)
            if roles[group_id_from_yp(y, b)] == "bias_aligned"
        ]
        conflicting_fgs_per_bg[bg_name] = [
            FOREGROUND_CLASSES[y]
            for y in range(NUM_FOREGROUND_CLASSES)
            if roles[group_id_from_yp(y, b)] == "bias_conflicting"
        ]

    shared_aligned_backgrounds = {
        bg: fgs for bg, fgs in aligned_fgs_per_bg.items() if len(fgs) >= 2
    }
    many_to_many_report = {
        "role_counts_per_foreground_class": per_class_roles,
        "aligned_foreground_classes_per_background": aligned_fgs_per_bg,
        "conflicting_foreground_classes_per_background": conflicting_fgs_per_bg,
        "shared_aligned_backgrounds": shared_aligned_backgrounds,
        "each_class_has_conflicting_group": all(
            per_class_roles[fg]["bias_conflicting"] >= 1 for fg in FOREGROUND_CLASSES
        ),
        "each_class_has_aligned_group": all(
            per_class_roles[fg]["bias_aligned"] >= 1 for fg in FOREGROUND_CLASSES
        ),
        "train_bg_column_totals": {
            BACKGROUND_CLASSES[b]: int(train_counts[:, b].sum())
            for b in range(NUM_BACKGROUND_CLASSES)
        },
        "total_train": int(train_counts.sum()),
        "total_val": int(val_counts.sum()),
        "total_test": int(test_counts.sum()),
        "total_dataset": int(train_counts.sum() + val_counts.sum() + test_counts.sum()),
        "floor_clamped_group_ids": floor_clamped_cells,
        "floor_warning": (
            f"Minimum-cell floor ({min_per_group}) clamped {len(floor_clamped_cells)} cell(s): "
            f"{floor_clamped_cells}. Review weight deviations in matrix_c_allocation.csv."
            if floor_clamped_cells
            else None
        ),
    }

    return MatrixCResult(
        weights=weights,
        roles=roles,
        train_counts=train_counts,
        val_counts=val_counts,
        test_counts=test_counts,
        cell_report=cell_report,
        row_summary=row_summary,
        many_to_many_report=many_to_many_report,
        floor_clamped_cells=floor_clamped_cells,
        reference_config=dict(matrix_cfg.get("reference", {})),
    )


def load_and_validate_matrix_c(
    matrix_yaml_path: Path | str,
    roles_csv_path: Optional[Path | str] = None,
) -> MatrixCResult:
    cfg = load_yaml(matrix_yaml_path)
    return validate_and_allocate_matrix_c(cfg, roles_csv_path=roles_csv_path)
