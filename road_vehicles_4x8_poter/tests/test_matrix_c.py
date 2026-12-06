"""Tests for Matrix C validation, constrained integer allocation, and group-role gates."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from src.utils.config import BACKGROUND_CLASSES, FOREGROUND_CLASSES, group_id_from_yp
from src.utils.matrix_c import (
    MatrixCValidationError,
    allocate_row_constrained,
    load_and_validate_matrix_c,
    validate_and_allocate_matrix_c,
)


def _valid_matrix_cfg():
    # Purely synthetic fixture weights/roles for unit testing ONLY (never written to configs/matrix_c.yaml)
    weights = {
        "car": {bg: w for bg, w in zip(BACKGROUND_CLASSES, [0.30, 0.25, 0.15, 0.10, 0.05, 0.05, 0.05, 0.05])},
        "motorcycle": {bg: w for bg, w in zip(BACKGROUND_CLASSES, [0.10, 0.05, 0.30, 0.25, 0.10, 0.05, 0.10, 0.05])},
        "truck": {bg: w for bg, w in zip(BACKGROUND_CLASSES, [0.35, 0.05, 0.05, 0.10, 0.30, 0.05, 0.05, 0.05])},
        "bicycle": {bg: w for bg, w in zip(BACKGROUND_CLASSES, [0.02, 0.02, 0.16, 0.05, 0.05, 0.05, 0.35, 0.30])},
    }
    roles = {
        "car": {
            "highway": "bias_aligned",
            "parking_lot": "bias_aligned",
            "downtown": "neutral",
            "bridge": "neutral",
            "construction_site": "neutral",
            "desert_road": "bias_conflicting",
            "park": "bias_conflicting",
            "forest_path": "bias_conflicting",
        },
        "motorcycle": {
            "highway": "neutral",
            "parking_lot": "bias_conflicting",
            "downtown": "bias_aligned",
            "bridge": "bias_aligned",
            "construction_site": "neutral",
            "desert_road": "bias_conflicting",
            "park": "neutral",
            "forest_path": "bias_conflicting",
        },
        "truck": {
            "highway": "bias_aligned",
            "parking_lot": "bias_conflicting",
            "downtown": "bias_conflicting",
            "bridge": "neutral",
            "construction_site": "bias_aligned",
            "desert_road": "neutral",
            "park": "bias_conflicting",
            "forest_path": "bias_conflicting",
        },
        "bicycle": {
            "highway": "bias_conflicting",
            "parking_lot": "bias_conflicting",
            "downtown": "neutral",
            "bridge": "neutral",
            "construction_site": "bias_conflicting",
            "desert_road": "bias_conflicting",
            "park": "bias_aligned",
            "forest_path": "bias_aligned",
        },
    }
    return {
        "semantics": "P(background | foreground)",
        "row_sum_tolerance": 1.0e-6,
        "train_images_per_foreground_class": 1800,
        "min_train_per_group": 60,
        "weights": weights,
        "group_roles": roles,
        "reference": {"default_mode": "standard_spurious"},
    }


def test_default_repo_matrix_c_is_unfilled_and_rejected():
    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(MatrixCValidationError, match="unfilled/null"):
        load_and_validate_matrix_c(
            repo_root / "configs" / "matrix_c.yaml",
            roles_csv_path=repo_root / "specs" / "reference_group_roles.csv",
        )


def test_rejects_null_weight_and_bad_row_sum():
    cfg = _valid_matrix_cfg()
    cfg_null = copy.deepcopy(cfg)
    cfg_null["weights"]["car"]["park"] = None
    with pytest.raises(MatrixCValidationError, match="unfilled/null weight"):
        validate_and_allocate_matrix_c(cfg_null)

    cfg_sum = copy.deepcopy(cfg)
    cfg_sum["weights"]["truck"]["highway"] = 0.40  # row sums to 1.05
    with pytest.raises(MatrixCValidationError, match="sums to"):
        validate_and_allocate_matrix_c(cfg_sum)


def test_rejects_missing_or_invalid_role_and_no_conflicting_group():
    cfg = _valid_matrix_cfg()
    cfg_missing = copy.deepcopy(cfg)
    cfg_missing["group_roles"]["bicycle"]["park"] = None
    with pytest.raises(MatrixCValidationError, match="unfilled/null group role"):
        validate_and_allocate_matrix_c(cfg_missing)

    cfg_no_conf = copy.deepcopy(cfg)
    for bg in BACKGROUND_CLASSES:
        cfg_no_conf["group_roles"]["car"][bg] = "bias_aligned"
    with pytest.raises(MatrixCValidationError, match="zero 'bias_conflicting'"):
        validate_and_allocate_matrix_c(cfg_no_conf)


def test_constrained_allocation_totals_floor_and_deviation_reporting():
    cfg = _valid_matrix_cfg()
    res = validate_and_allocate_matrix_c(cfg)

    assert res.train_counts.shape == (4, 8)
    assert res.train_counts.sum() == 7200
    assert (res.train_counts.sum(axis=1) == 1800).all()
    assert int(res.train_counts.min()) >= 60
    assert res.val_counts.sum() == 1920 and int(res.val_counts.min()) == 60
    assert res.test_counts.sum() == 2880 and int(res.test_counts.min()) == 90

    # bicycle highway (0.02 -> 36) and parking_lot (0.02 -> 36) must be floor-clamped to 60 and reported!
    assert group_id_from_yp(3, 0) in res.floor_clamped_cells
    assert group_id_from_yp(3, 1) in res.floor_clamped_cells
    assert int(res.train_counts[3, 0]) == 60
    assert int(res.train_counts[3, 1]) == 60
    assert res.many_to_many_report["floor_warning"] is not None
    assert "highway" in res.many_to_many_report["shared_aligned_backgrounds"]


def test_allocate_row_exact_when_above_floor():
    counts, ideal, _ = allocate_row_constrained([0.25, 0.25, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625])
    assert int(counts.sum()) == 1800
    assert int(counts.min()) >= 60
    assert np.max(np.abs(counts - ideal)) <= 1.0
