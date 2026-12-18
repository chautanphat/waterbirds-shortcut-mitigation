"""Regression checks for the offline allocation decomposition."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_audit_a_permutation import decompose


def test_same_weight_multiset_different_allocation():
    frame = pd.DataFrame({
        "y": [0] * 8, "class_name": ["class"] * 8,
        "group_id": [0] * 4 + [1] * 4, "group_name": ["g0"] * 4 + ["g1"] * 4,
        "conflict": [True] * 4 + [False] * 4,
    })
    between, _, _ = decompose(frame.assign(p=[.20] * 4 + [.05] * 4), draws=8)
    within, _, _ = decompose(frame.assign(p=[.20,.20,.05,.05] * 2), draws=8)
    for key in ("ess","relative_ess","C_ref","expected_images"):
        assert between[key] == pytest.approx(within[key])
    assert (between["B_q"], between["W_q"], between["conflict_mass"]) == pytest.approx((.36,0,.8))
    assert (within["B_q"], within["W_q"], within["conflict_mass"]) == pytest.approx((0,.36,.5))


def test_cold_temperature_handles_tiny_and_zero_mass_groups():
    frame = pd.DataFrame({
        "y": [0] * 6, "class_name": ["class"] * 6,
        "group_id": [0,0,1,1,2,2], "group_name": ["g0","g0","g1","g1","g2","g2"],
        "conflict": [False,False,True,True,False,False],
        "p": [1.,0.,1e-220,2e-220,0.,0.],
    })
    stats, _, groups = decompose(frame, draws=6)
    assert stats["B_q"] + stats["W_q"] == pytest.approx(5)
    assert groups.loc[groups.group_id.eq(1),"relative_group_ess"].item() == pytest.approx(.9)
    assert np.isnan(groups.loc[groups.group_id.eq(2),"relative_group_ess"].item())
