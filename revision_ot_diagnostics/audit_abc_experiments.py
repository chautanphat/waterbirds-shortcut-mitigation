"""Independent verification and table builder for the A/B/C assignment experiments.

Audits both NICO++ B2 (9 runs: 3 historical A + 6 B/C) and RoadVehicles truck-rare
(9 runs: 3 historical A + 6 B/C) directly from per-image test predictions, validation
traces, sampling probability vectors, and frozen bundle hashes.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "revision_ot_diagnostics"
EXTRACTED = REV / "extracted"
INCOMING = REV / "incoming_zips"
OUT = REV / "evidence/abc_retraining"
RV_ROLES_CSV = ROOT / "road_vehicles_4x8_poter/specs/reference_group_roles.csv"

EXPECTED_ZIP_HASHES = {
    "NICO_B2_ABC_results.zip": "5e47906cdfb43b21fdf0a353f329481ee75be035050655dd3727f21bf4826769",
    "TruckRare_ABC_results.zip": "1be7b831019ff08a9a93d4602decafafa44bd9e4b4dfa277e3d1c210bbc7f99d",
}

T_CRIT_DF2_95 = 4.302652729911275


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def paired_t_ci95(values: np.ndarray) -> tuple[float, float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1))
    half = T_CRIT_DF2_95 * sd / math.sqrt(len(vals))
    return mean, sd, mean - half, mean + half


def verify_incoming_zips() -> dict[str, dict]:
    info = {}
    for name, expected in EXPECTED_ZIP_HASHES.items():
        path = INCOMING / name
        actual = sha256_file(path)
        assert actual == expected, f"ZIP hash mismatch for {name}: {actual} != {expected}"
        with ZipFile(path) as zf:
            assert zf.testzip() is None, f"ZIP CRC failure for {name}"
            n_members = len(zf.namelist())
        info[name] = {"sha256": actual, "size_bytes": path.stat().st_size, "members": n_members}
    return info


def audit_b2(root: Path) -> tuple[list[dict], pd.DataFrame, dict]:
    bundle = root / "bundle"
    hashes = json.loads((bundle / "bundle_hashes.json").read_text(encoding="utf-8"))
    for rel, expected in hashes.items():
        fpath = bundle / rel
        assert sha256_file(fpath) == expected, f"B2 bundle hash mismatch: {rel}"

    manifest = pd.read_csv(bundle / "b2_manifest.csv")
    train = manifest[manifest.split_name == "train"].copy().reset_index(drop=True)
    test = manifest[manifest.split_name == "test"].copy().set_index("img_id", verify_integrity=True)
    assert len(train) == 5400 and len(test) == 1800
    assert test.group_id.nunique() == 36 and (test.groupby("group_id").size() == 50).all()

    group_info = (
        manifest[["group_id", "y", "class_name", "context_name", "role"]]
        .drop_duplicates("group_id")
        .sort_values("group_id")
        .set_index("group_id")
    )
    conflict_mask = train.role.to_numpy() == "C"
    class_counts = np.bincount(train.y.to_numpy(), minlength=6).astype(np.float64)
    ess_ceil = float((6.0 ** 2) / np.sum(1.0 / class_counts))

    assignments = np.load(bundle / "assignments.npz")
    p_A_ref = assignments["p"].astype(np.float64)
    np.testing.assert_array_equal(assignments["img_ids"], train.img_id.to_numpy())
    grp_p_A = np.bincount(train.group_id.to_numpy(), weights=p_A_ref, minlength=36)

    cpu_alloc = pd.read_csv(bundle / "cpu_allocation.csv")
    val_summary = pd.read_csv(root / "validation.csv")
    test_res_csv = pd.read_csv(root / "test_results.csv")
    paired_res_csv = pd.read_csv(root / "paired_results.csv")
    env_info = json.loads((root / "environment.json").read_text(encoding="utf-8"))

    run_rows = []
    group_acc_by_run: dict[tuple[str, int], pd.Series] = {}
    group_mass_by_arm: dict[str, list[np.ndarray]] = {"A": [], "B": [], "C": []}

    runs = [("A", s, bundle / f"historical/A_s{s}") for s in (1, 2, 3)] + [
        (arm, s, root / f"runs/{arm}_s{s}") for arm in ("B", "C") for s in (1, 2, 3)
    ]

    for arm, seed, rdir in runs:
        cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
        vc = json.loads((rdir / "validation_complete.json").read_text(encoding="utf-8"))
        assert cfg["seed"] == seed and vc["seed"] == seed and vc["epochs_completed"] == 100
        assert cfg["epochs"] == 100 and cfg["batch_size"] == 128 and cfg["lr"] == 1e-5
        assert cfg["weight_decay"] == 1.0 and cfg["fast_dro_rho"] == 0.5
        assert cfg["amp_fp16"] is True and cfg["augment_data"] is True

        val_df = pd.read_csv(rdir / "val.csv")
        np.testing.assert_array_equal(val_df["epoch"].to_numpy(), np.arange(100))
        best = val_df.sort_values(["val_wga", "val_avg", "epoch"], ascending=[False, False, True]).iloc[0]
        best_epoch = int(best["epoch"])
        assert best_epoch == int(vc["best_epoch"]), f"B2 {arm}_s{seed} best_epoch mismatch"

        if arm != "A":
            vrow = val_summary[(val_summary.arm == arm) & (val_summary.seed == seed)].iloc[0]
            assert int(vrow["best_epoch"]) == best_epoch
            assert int(vrow["epochs_completed"]) == 100
            ev = json.loads((rdir / "test_eval.json").read_text(encoding="utf-8"))
            assert int(ev["best_epoch"]) == best_epoch
        else:
            ev = None

        pred = pd.read_csv(rdir / "test_predictions.csv")
        assert pred.img_id.is_unique and len(pred) == 1800
        pred = pred.set_index("img_id", verify_integrity=True).loc[test.index]
        np.testing.assert_array_equal(pred.y_true.to_numpy(), test.y.to_numpy())
        np.testing.assert_array_equal(pred.group_id.to_numpy(), test.group_id.to_numpy())
        correct = pred.y_true.to_numpy() == pred.y_pred.to_numpy()
        np.testing.assert_array_equal(correct, pred.correct.to_numpy().astype(bool))

        grp_acc = pd.Series(correct, index=test.index).groupby(test.group_id).mean() * 100.0
        group_acc_by_run[(arm, seed)] = grp_acc
        wga = float(grp_acc.min())
        worst4 = float(grp_acc.nsmallest(4).mean())
        overall = float(correct.mean() * 100.0)
        worst_gids = sorted(int(g) for g in grp_acc.index[np.isclose(grp_acc, wga, atol=1e-12)])
        worst_names = [f"{group_info.loc[g, 'class_name']}/{group_info.loc[g, 'context_name']}" for g in worst_gids]

        if ev is not None:
            np.testing.assert_allclose(wga, ev["test_wga"], atol=1e-9)
            np.testing.assert_allclose(worst4, ev["worst4"], atol=1e-9)
            np.testing.assert_allclose(overall, ev["test_avg"], atol=1e-9)

        tr_row = test_res_csv[(test_res_csv.arm == arm) & (test_res_csv.seed == seed)].iloc[0]
        assert int(tr_row["best_epoch"]) == best_epoch
        np.testing.assert_allclose(wga, float(tr_row["test_wga"]), atol=1e-9)
        np.testing.assert_allclose(worst4, float(tr_row["worst4"]), atol=1e-9)
        np.testing.assert_allclose(overall, float(tr_row["test_avg"]), atol=1e-9)

        # Sampling vector verification
        if arm == "A":
            p_expected = p_A_ref
            p_actual = p_A_ref
            # Also cross-check against extracted E1 historical sampling_probabilities.csv if present
            e1_samp = EXTRACTED / f"nico_b2_e1/runs/matched_s{seed}/sampling_probabilities.csv"
            if e1_samp.is_file():
                s_df = pd.read_csv(e1_samp, float_precision="round_trip")
                np.testing.assert_array_equal(s_df.img_id.to_numpy(), train.img_id.to_numpy())
                np.testing.assert_allclose(s_df.p.to_numpy(), p_A_ref, atol=1e-15, rtol=1e-12)
        else:
            p_expected = p_A_ref[assignments[f"{arm}{seed}"]]
            s_df = pd.read_csv(rdir / "sampling_probabilities.csv", float_precision="round_trip")
            assert s_df.img_id.is_unique and len(s_df) == 5400
            s_df = s_df.set_index("img_id", verify_integrity=True).loc[train.img_id].reset_index()
            np.testing.assert_array_equal(s_df.group_id.to_numpy(), train.group_id.to_numpy())
            p_actual = s_df.p.to_numpy(dtype=np.float64)
            np.testing.assert_allclose(p_actual, p_expected, atol=1e-15, rtol=1e-12)

        # Class mass & multiset invariants
        class_sums = np.bincount(train.y.to_numpy(), weights=p_actual, minlength=6)
        np.testing.assert_allclose(class_sums, np.full(6, 1.0 / 6.0), atol=1e-12)
        if arm == "B":
            for g in range(36):
                m = train.group_id.to_numpy() == g
                np.testing.assert_allclose(np.sort(p_actual[m]), np.sort(p_A_ref[m]), atol=1e-15, rtol=1e-12)
        elif arm == "C":
            for c in range(6):
                m = train.y.to_numpy() == c
                np.testing.assert_allclose(np.sort(p_actual[m]), np.sort(p_A_ref[m]), atol=1e-15, rtol=1e-12)

        ess = float(1.0 / (p_actual @ p_actual))
        rel_ess_pct = 100.0 * ess / ess_ceil
        exp_distinct = float(np.sum(-np.expm1(5400 * np.log1p(-p_actual))))
        conflict_mass_pct = float(100.0 * p_actual[conflict_mask].sum())
        grp_p = np.bincount(train.group_id.to_numpy(), weights=p_actual, minlength=36)
        group_mass_by_arm[arm].append(grp_p * 100.0)
        group_tv_pp = float(50.0 * np.abs(grp_p - grp_p_A).sum())
        image_tv_pp = float(50.0 * np.abs(p_actual - p_A_ref).sum())

        cpu_r = cpu_alloc[cpu_alloc.arm == "A"].iloc[0] if arm == "A" else cpu_alloc[(cpu_alloc.arm == arm) & (cpu_alloc.seed == str(seed))].iloc[0]
        np.testing.assert_allclose(ess, float(cpu_r["ess"]), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(rel_ess_pct / 100.0, float(cpu_r["relative_ess"]), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(exp_distinct, float(cpu_r["expected_images"]), rtol=1e-11, atol=1e-9)
        np.testing.assert_allclose(conflict_mass_pct, float(cpu_r["conflict_mass_pct"]), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(group_tv_pp, float(cpu_r["group_tv_pp"]), rtol=1e-9, atol=1e-10)
        assert sha256_bytes(p_expected.astype("<f8").tobytes()) == cpu_r["vector_sha256"]

        run_rows.append(dict(
            dataset="NICO++ B2", arm=arm, seed=seed, epochs=100, best_epoch=best_epoch,
            val_wga=float(best["val_wga"]), val_avg=float(best["val_avg"]),
            test_wga=wga, worst4=worst4, test_avg=overall,
            worst_groups=",".join(map(str, worst_gids)),
            worst_group_names="; ".join(worst_names),
            runtime_minutes=float(vc["runtime_minutes"]),
            ess=ess, rel_ess_pct=rel_ess_pct, expected_images=exp_distinct,
            conflict_mass_pct=conflict_mass_pct, group_tv_pp=group_tv_pp, image_tv_pp=image_tv_pp,
            max_prob_diff=float(np.max(np.abs(p_actual - p_expected))),
        ))

    # Cross-check paired_results.csv
    rmap = {(r["arm"], r["seed"]): r for r in run_rows}
    for pr in paired_res_csv.itertuples():
        a, b = pr.contrast.split("-")
        np.testing.assert_allclose(rmap[(a, pr.seed)]["test_wga"] - rmap[(b, pr.seed)]["test_wga"], pr.test_wga, atol=1e-9)
        np.testing.assert_allclose(rmap[(a, pr.seed)]["worst4"] - rmap[(b, pr.seed)]["worst4"], pr.worst4, atol=1e-9)
        np.testing.assert_allclose(rmap[(a, pr.seed)]["test_avg"] - rmap[(b, pr.seed)]["test_avg"], pr.test_avg, atol=1e-9)

    # Per-group detail table (36 groups)
    train_counts = train.groupby("group_id").size()
    grp_rows = []
    for g in range(36):
        acc_A = float(np.mean([group_acc_by_run[("A", s)].loc[g] for s in (1, 2, 3)]))
        acc_B = float(np.mean([group_acc_by_run[("B", s)].loc[g] for s in (1, 2, 3)]))
        acc_C = float(np.mean([group_acc_by_run[("C", s)].loc[g] for s in (1, 2, 3)]))
        m_A = float(np.mean([v[g] for v in group_mass_by_arm["A"]]))
        m_B = float(np.mean([v[g] for v in group_mass_by_arm["B"]]))
        m_C = float(np.mean([v[g] for v in group_mass_by_arm["C"]]))
        grp_rows.append(dict(
            group_id=g, class_name=group_info.loc[g, "class_name"], context_name=group_info.loc[g, "context_name"],
            role=group_info.loc[g, "role"], n_train=int(train_counts.loc[g]),
            mass_A_pct=m_A, mass_B_pct=m_B, mass_C_mean_pct=m_C,
            acc_A_pct=acc_A, acc_B_pct=acc_B, acc_C_pct=acc_C,
            delta_AB_pp=acc_A - acc_B, delta_AC_pp=acc_A - acc_C,
        ))
    meta_info = {
        "bundle_hashes_verified": len(hashes),
        "environment": env_info,
        "manifest_sha256": sha256_file(bundle / "b2_manifest.csv"),
        "n_train": 5400, "n_val": 360, "n_test": 1800, "n_groups": 36, "test_per_group": 50,
    }
    return run_rows, pd.DataFrame(grp_rows), meta_info


def audit_truck_rare(root: Path) -> tuple[list[dict], pd.DataFrame, dict]:
    bundle = root / "bundle"
    hashes = json.loads((bundle / "bundle_hashes.json").read_text(encoding="utf-8"))
    proto_sha = (root / "protocol.sha256").read_text(encoding="utf-8").strip()
    assert proto_sha == sha256_file(bundle / "bundle_hashes.json")
    for rel, expected in hashes.items():
        fpath = bundle / rel
        assert sha256_file(fpath) == expected, f"TruckRare bundle hash mismatch: {rel}"

    contract = json.loads((bundle / "contract.json").read_text(encoding="utf-8"))
    meta_path = bundle / "metadata.csv"
    meta_sha = sha256_file(meta_path)
    assert meta_sha == contract["metadata"]
    meta = pd.read_csv(meta_path)
    meta["group_id"] = meta.y * 8 + meta.place

    train = meta[meta.split == 0].copy().reset_index(drop=True)
    test = meta[meta.split == 2].copy().set_index("img_id", verify_integrity=True)
    assert len(train) == 2000 and len(test) == 2880
    assert test.group_id.nunique() == 32 and (test.groupby("group_id").size() == 90).all()

    roles_df = pd.read_csv(RV_ROLES_CSV).set_index("group_id")
    role_short = {"bias_aligned": "A", "neutral": "N", "bias_conflicting": "C"}
    conflict_mask = np.array([roles_df.loc[g, "role"] == "bias_conflicting" for g in train.group_id])

    class_counts = np.bincount(train.y.to_numpy(), minlength=4).astype(np.float64)
    ess_ceil = float((4.0 ** 2) / np.sum(1.0 / class_counts))

    assignments = np.load(bundle / "assignments.npz")
    p_A_ref = assignments["p"].astype(np.float64)
    np.testing.assert_array_equal(assignments["img_ids"], train.img_id.to_numpy())
    grp_p_A = np.bincount(train.group_id.to_numpy(), weights=p_A_ref, minlength=32)

    cpu_alloc = pd.read_csv(bundle / "cpu_allocation.csv")
    test_res_csv = pd.read_csv(root / "test_results.csv")
    paired_res_csv = pd.read_csv(root / "paired_results.csv")

    run_rows = []
    group_acc_by_run: dict[tuple[str, int], pd.Series] = {}
    group_mass_by_arm: dict[str, list[np.ndarray]] = {"A": [], "B": [], "C": []}
    env_records = {}

    runs = [("A", s, bundle / f"historical/A_s{s}") for s in (1, 2, 3)] + [
        (arm, s, root / f"{arm}_s{s}") for arm in ("B", "C") for s in (1, 2, 3)
    ]

    for arm, seed, rdir in runs:
        cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
        ev = json.loads((rdir / "test_eval.json").read_text(encoding="utf-8"))
        assert cfg["seed"] == seed == ev["seed"] and ev["epochs_completed"] == 300
        assert cfg["epochs"] == 300 and cfg["batch_size"] == 128 and cfg["lr"] == 1e-5
        assert cfg["weight_decay"] == 1.0 and cfg["fast_dro_rho"] == 0.5
        assert cfg["amp_fp16"] is True and cfg["augment_data"] is True
        assert cfg["metadata_sha256"] == meta_sha == ev["metadata_sha256"]
        assert cfg["ot_summary"]["mode"] == ("global_auto_ess" if arm == "A" else f"assignment_{arm}")

        if (rdir / "environment.json").is_file():
            env_records[f"{arm}_s{seed}"] = json.loads((rdir / "environment.json").read_text(encoding="utf-8"))

        val_df = pd.read_csv(rdir / "val.csv")
        np.testing.assert_array_equal(val_df["epoch"].to_numpy(), np.arange(300))
        best = val_df.sort_values(["val_wga", "val_avg", "epoch"], ascending=[False, False, True]).iloc[0]
        best_epoch = int(best["epoch"])
        assert best_epoch == int(ev["best_epoch"]), f"TruckRare {arm}_s{seed} best_epoch mismatch"

        pred = pd.read_csv(rdir / "test_predictions.csv")
        assert pred.img_id.is_unique and len(pred) == 2880
        pred = pred.set_index("img_id", verify_integrity=True).loc[test.index]
        np.testing.assert_array_equal(pred.y_true.to_numpy(), test.y.to_numpy())
        np.testing.assert_array_equal(pred.group_id.to_numpy(), test.group_id.to_numpy())
        correct = pred.y_true.to_numpy() == pred.y_pred.to_numpy()
        np.testing.assert_array_equal(correct.astype(int), pred.correct.to_numpy())

        grp_acc = pd.Series(correct, index=test.index).groupby(test.group_id).mean() * 100.0
        group_acc_by_run[(arm, seed)] = grp_acc
        wga = float(grp_acc.min())
        worst4 = float(grp_acc.nsmallest(4).mean())
        overall = float(correct.mean() * 100.0)
        worst_gids = sorted(int(g) for g in grp_acc.index[np.isclose(grp_acc, wga, atol=1e-12)])
        worst_names = [f"{roles_df.loc[g, 'foreground_class']}/{roles_df.loc[g, 'background_class']}" for g in worst_gids]

        np.testing.assert_allclose(wga, ev["test_wga_percent"], atol=1e-4)
        np.testing.assert_allclose(overall, ev["test_avg_percent"], atol=1e-4)

        tr_row = test_res_csv[(test_res_csv.arm == arm) & (test_res_csv.seed == seed)].iloc[0]
        assert int(tr_row["best_epoch"]) == best_epoch
        np.testing.assert_allclose(wga, float(tr_row["test_wga"]), atol=1e-9)
        np.testing.assert_allclose(worst4, float(tr_row["worst4"]), atol=1e-9)
        np.testing.assert_allclose(overall, float(tr_row["test_avg"]), atol=1e-9)

        # Sampling vector verification
        npz_path = bundle / (f"A_s1.npz" if arm == "A" else f"{arm}_s{seed}.npz")
        p_npz = np.load(npz_path)["p"].astype(np.float64)
        p_expected = p_A_ref if arm == "A" else p_A_ref[assignments[f"{arm}{seed}"]]
        np.testing.assert_allclose(p_npz, p_expected, atol=1e-15, rtol=1e-12)

        s_df = pd.read_csv(rdir / "sampling_probabilities.csv", float_precision="round_trip")
        assert s_df.img_id.is_unique and len(s_df) == 2000
        s_df = s_df.set_index("img_id", verify_integrity=True).loc[train.img_id].reset_index()
        np.testing.assert_array_equal(s_df.group_id.to_numpy(), train.group_id.to_numpy())
        p_actual = s_df.p.to_numpy(dtype=np.float64)
        np.testing.assert_allclose(p_actual, p_expected, atol=1e-15, rtol=1e-12)

        class_sums = np.bincount(train.y.to_numpy(), weights=p_actual, minlength=4)
        np.testing.assert_allclose(class_sums, np.full(4, 0.25), atol=1e-12)
        if arm == "B":
            for g in range(32):
                m = train.group_id.to_numpy() == g
                np.testing.assert_allclose(np.sort(p_actual[m]), np.sort(p_A_ref[m]), atol=1e-15, rtol=1e-12)
        elif arm == "C":
            for c in range(4):
                m = train.y.to_numpy() == c
                np.testing.assert_allclose(np.sort(p_actual[m]), np.sort(p_A_ref[m]), atol=1e-15, rtol=1e-12)

        ess = float(1.0 / (p_actual @ p_actual))
        rel_ess_pct = 100.0 * ess / ess_ceil
        exp_distinct = float(np.sum(-np.expm1(2000 * np.log1p(-p_actual))))
        conflict_mass_pct = float(100.0 * p_actual[conflict_mask].sum())
        grp_p = np.bincount(train.group_id.to_numpy(), weights=p_actual, minlength=32)
        group_mass_by_arm[arm].append(grp_p * 100.0)
        group_tv_pp = float(50.0 * np.abs(grp_p - grp_p_A).sum())
        image_tv_pp = float(50.0 * np.abs(p_actual - p_A_ref).sum())

        cpu_r = cpu_alloc[cpu_alloc.arm == "A"].iloc[0] if arm == "A" else cpu_alloc[(cpu_alloc.arm == arm) & (cpu_alloc.seed == str(seed))].iloc[0]
        np.testing.assert_allclose(ess, float(cpu_r["ess"]), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(rel_ess_pct / 100.0, float(cpu_r["relative_ess"]), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(exp_distinct, float(cpu_r["expected_images"]), rtol=1e-11, atol=1e-9)
        np.testing.assert_allclose(conflict_mass_pct, float(cpu_r["conflict_mass_pct"]), rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(group_tv_pp, float(cpu_r["group_tv_pp"]), rtol=1e-9, atol=1e-10)
        assert sha256_bytes(p_expected.astype("<f8").tobytes()) == cpu_r["vector_sha256"]

        run_rows.append(dict(
            dataset="Truck-rare", arm=arm, seed=seed, epochs=300, best_epoch=best_epoch,
            val_wga=float(best["val_wga"]), val_avg=float(best["val_avg"]),
            test_wga=wga, worst4=worst4, test_avg=overall,
            worst_groups=",".join(map(str, worst_gids)),
            worst_group_names="; ".join(worst_names),
            runtime_minutes=float(ev["runtime_minutes"]),
            ess=ess, rel_ess_pct=rel_ess_pct, expected_images=exp_distinct,
            conflict_mass_pct=conflict_mass_pct, group_tv_pp=group_tv_pp, image_tv_pp=image_tv_pp,
            max_prob_diff=float(np.max(np.abs(p_actual - p_expected))),
        ))

    rmap = {(r["arm"], r["seed"]): r for r in run_rows}
    for pr in paired_res_csv.itertuples():
        a, b = pr.contrast.split("-")
        np.testing.assert_allclose(rmap[(a, pr.seed)]["test_wga"] - rmap[(b, pr.seed)]["test_wga"], pr.test_wga, atol=1e-9)
        np.testing.assert_allclose(rmap[(a, pr.seed)]["worst4"] - rmap[(b, pr.seed)]["worst4"], pr.worst4, atol=1e-9)
        np.testing.assert_allclose(rmap[(a, pr.seed)]["test_avg"] - rmap[(b, pr.seed)]["test_avg"], pr.test_avg, atol=1e-9)

    train_counts = train.groupby("group_id").size()
    grp_rows = []
    for g in range(32):
        acc_A = float(np.mean([group_acc_by_run[("A", s)].loc[g] for s in (1, 2, 3)]))
        acc_B = float(np.mean([group_acc_by_run[("B", s)].loc[g] for s in (1, 2, 3)]))
        acc_C = float(np.mean([group_acc_by_run[("C", s)].loc[g] for s in (1, 2, 3)]))
        m_A = float(np.mean([v[g] for v in group_mass_by_arm["A"]]))
        m_B = float(np.mean([v[g] for v in group_mass_by_arm["B"]]))
        m_C = float(np.mean([v[g] for v in group_mass_by_arm["C"]]))
        grp_rows.append(dict(
            group_id=g, class_name=roles_df.loc[g, "foreground_class"],
            context_name=roles_df.loc[g, "background_class"],
            role=role_short[roles_df.loc[g, "role"]], n_train=int(train_counts.loc[g]),
            mass_A_pct=m_A, mass_B_pct=m_B, mass_C_mean_pct=m_C,
            acc_A_pct=acc_A, acc_B_pct=acc_B, acc_C_pct=acc_C,
            delta_AB_pp=acc_A - acc_B, delta_AC_pp=acc_A - acc_C,
        ))
    meta_info = {
        "bundle_hashes_verified": len(hashes),
        "protocol_sha256": proto_sha,
        "environment": env_records.get("B_s1"),
        "manifest_sha256": meta_sha,
        "n_train": 2000, "n_val": 960, "n_test": 2880, "n_groups": 32, "test_per_group": 90,
    }
    return run_rows, pd.DataFrame(grp_rows), meta_info


def write_group_appendix_tex(truck_groups: pd.DataFrame, b2_groups: pd.DataFrame) -> None:
    tex_path = ROOT / "paper_ot_diagnostics/sections/10_abc_group_tables.tex"

    def esc(s: str) -> str:
        return str(s).replace("_", r"\_")

    def render_table(df: pd.DataFrame, caption: str, label: str) -> str:
        lines = [
            r"\begin{table}[tbp]",
            r"\centering\scriptsize",
            r"\setlength{\tabcolsep}{1.8pt}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\begin{tabular}{@{}rllcrrrrrrrr@{}}",
            r"\toprule",
            r"ID & Class & Context & Role & $n_{\mathrm{tr}}$ & $P_g^{A,B}$ & $\bar{P}_g^{C}$ & Acc $A$ & Acc $B$ & Acc $C$ & $\Delta_{A-B}$ & $\Delta_{A-C}$ \\",
            r"\midrule",
        ]
        for r in df.itertuples():
            dab = 0.0 if abs(r.delta_AB_pp) < 1e-12 else r.delta_AB_pp
            dac = 0.0 if abs(r.delta_AC_pp) < 1e-12 else r.delta_AC_pp
            lines.append(
                f"{r.group_id} & {esc(r.class_name)} & {esc(r.context_name)} & {r.role} & {r.n_train} & "
                f"{r.mass_A_pct:.2f} & {r.mass_C_mean_pct:.2f} & "
                f"{r.acc_A_pct:.2f} & {r.acc_B_pct:.2f} & {r.acc_C_pct:.2f} & "
                f"${dab:+.2f}$ & ${dac:+.2f}$ \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines)

    content = "\n\n".join([
        "% Auto-generated by revision_ot_diagnostics/render_assignment_revision.py",
        r"\section{Group-level assignment and test performance}",
        r"Tables~\ref{tab:abc_groups_truck} and \ref{tab:abc_groups_b2} report the training inventory, group draw mass, and test accuracy for every class--context group. The accompanying CPU artifact also records the seed-level contrasts.",
        render_table(
            truck_groups,
            r"RoadVehicles truck-rare A/B/C per-group verification (32 groups, 90 balanced test images/group). "
            r"Role denotes aligned (A), neutral (N), or predefined conflicting (C). Group draw mass (\%) is shared by arms A and B and averaged across three permutations for arm C. Accuracies (\%) and differences (pp) average over seeds 1--3.",
            "tab:abc_groups_truck",
        ),
        render_table(
            b2_groups,
            r"NICO++ B2 A/B/C per-group verification (36 groups, 50 balanced test images/group). "
            r"Role denotes aligned (A) or predefined conflicting (C). Group draw mass (\%) is shared by arms A and B and averaged across five permutations for arm C. Accuracies (\%) and differences (pp) average over Fast-DRO seeds 41001--41005.",
            "tab:abc_groups_b2",
        ),
    ]) + "\n"
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(content, encoding="utf-8")


def write_arm_table(runs: pd.DataFrame) -> None:
    lines = [
        r"% Auto-generated by revision_ot_diagnostics/render_assignment_revision.py",
        r"\begin{table}[tbp]\centering\small",
        r"\caption{Fast-DRO retraining with the same weight multiset on each allocation. Metrics are test percentages. Parentheses give individual WGA values in ascending seed order (1--3 on truck-rare, 41001--41005 on B2). All arms hold $E/E_{\max}=43\%$ and expected overall image coverage fixed.}",
        r"\label{tab:abc_arms}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llrrrr@{}}\toprule",
        r"Allocation & Arm & WGA (by seed) & Worst-4 & Overall & Conflict mass \\",
        r"\midrule",
    ]
    for dataset, rows in runs.groupby("dataset", sort=False):
        for i, (arm, fits) in enumerate(rows.groupby("arm", sort=True)):
            name = dataset if i == 0 else ""
            seeds = ", ".join(f"{value:.1f}".removesuffix(".0") for value in fits.sort_values("seed").test_wga)
            lines.append(
                f"{name} & {arm} & {fits.test_wga.mean():.2f} ({seeds}) & "
                f"{fits.worst4.mean():.2f} & {fits.test_avg.mean():.2f} & "
                f"{fits.conflict_mass_pct.mean():.2f} " + r"\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    (ROOT / "paper_ot_diagnostics/sections/05_abc_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    zip_info = verify_incoming_zips()

    with TemporaryDirectory(dir=OUT) as scratch:
        work = Path(scratch)
        for name in zip_info:
            with ZipFile(INCOMING / name) as archive:
                archive.extractall(work / Path(name).stem)
        truck_rows, truck_groups, truck_meta = audit_truck_rare(work / "TruckRare_ABC_results")
        b2_rows, b2_groups, b2_meta = audit_b2(work / "NICO_B2_ABC_results")

    all_runs = pd.DataFrame(truck_rows + b2_rows)
    all_runs.to_csv(OUT / "abc_run_metrics.csv", index=False)
    truck_groups.to_csv(OUT / "abc_group_details_truck_rare.csv", index=False)
    b2_groups.to_csv(OUT / "abc_group_details_nico_b2.csv", index=False)

    arm_summary_rows = []
    paired_rows = []
    paired_summary_rows = []

    for dataset in ["Truck-rare", "NICO++ B2"]:
        sub = all_runs[all_runs.dataset == dataset]
        for arm in ["A", "B", "C"]:
            a = sub[sub.arm == arm].sort_values("seed")
            arm_summary_rows.append(dict(
                dataset=dataset, arm=arm,
                wga_s1=float(a.iloc[0]["test_wga"]),
                wga_s2=float(a.iloc[1]["test_wga"]),
                wga_s3=float(a.iloc[2]["test_wga"]),
                wga_mean=float(a["test_wga"].mean()),
                wga_sd=float(a["test_wga"].std(ddof=1)),
                worst4_mean=float(a["worst4"].mean()),
                worst4_sd=float(a["worst4"].std(ddof=1)),
                overall_mean=float(a["test_avg"].mean()),
                overall_sd=float(a["test_avg"].std(ddof=1)),
                rel_ess_pct=float(a["rel_ess_pct"].mean()),
                expected_images=float(a["expected_images"].mean()),
                conflict_mass_mean_pct=float(a["conflict_mass_pct"].mean()),
                group_tv_mean_pp=float(a["group_tv_pp"].mean()),
            ))

        idx = sub.set_index(["arm", "seed"])
        for a, b in [("A", "C"), ("A", "B"), ("B", "C")]:
            cname = f"{a}-{b}"
            dwgas, dw4s, davgs = [], [], []
            for s in (1, 2, 3):
                dwga = float(idx.loc[(a, s), "test_wga"] - idx.loc[(b, s), "test_wga"])
                dw4 = float(idx.loc[(a, s), "worst4"] - idx.loc[(b, s), "worst4"])
                davg = float(idx.loc[(a, s), "test_avg"] - idx.loc[(b, s), "test_avg"])
                dwgas.append(dwga)
                dw4s.append(dw4)
                davgs.append(davg)
                paired_rows.append(dict(dataset=dataset, contrast=cname, seed=s,
                                        delta_wga=dwga, delta_worst4=dw4, delta_overall=davg))
            w_m, w_sd, w_lo, w_hi = paired_t_ci95(np.array(dwgas))
            w4_m, w4_sd, w4_lo, w4_hi = paired_t_ci95(np.array(dw4s))
            o_m, o_sd, o_lo, o_hi = paired_t_ci95(np.array(davgs))
            paired_summary_rows.append(dict(
                dataset=dataset, contrast=cname,
                dwga_s1=dwgas[0], dwga_s2=dwgas[1], dwga_s3=dwgas[2],
                dwga_mean=w_m, dwga_sd=w_sd, dwga_ci95_lo=w_lo, dwga_ci95_hi=w_hi,
                dworst4_mean=w4_m, dworst4_sd=w4_sd, dworst4_ci95_lo=w4_lo, dworst4_ci95_hi=w4_hi,
                doverall_mean=o_m, doverall_sd=o_sd, doverall_ci95_lo=o_lo, doverall_ci95_hi=o_hi,
            ))

    arms = pd.DataFrame(arm_summary_rows)
    arms.to_csv(OUT / "abc_arm_summary.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(OUT / "abc_paired_results.csv", index=False)
    paired_sum_df = pd.DataFrame(paired_summary_rows)
    paired_sum_df.to_csv(OUT / "abc_paired_summary.csv", index=False)

    summary = {
        "status": "PASS",
        "runs_verified": len(all_runs),
        "incoming_zips": zip_info,
        "truck_rare": truck_meta,
        "nico_b2": b2_meta,
    }
    (OUT / "abc_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("PASS: Independently verified all 18 A/B/C runs (9 Truck-rare + 9 NICO++ B2).")
    print(paired_sum_df[["dataset", "contrast", "dwga_mean", "dwga_ci95_lo", "dwga_ci95_hi", "dworst4_mean", "doverall_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
