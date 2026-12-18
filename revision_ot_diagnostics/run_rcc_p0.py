"""CPU-only RCC audit on the frozen RoadVehicles and NICO++ training manifests."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "baselines/poter"))
from ot_reweight import (
    _class_weights_from_temp,
    compute_auto_ess_weights,
    compute_global_auto_ess_weights,
)

OUTPUT = HERE / "evidence/rcc_p0"
CAP = 20
T_GRID = np.geomspace(1e-3, 100, 401)
TARGETS = tuple(i / 100 for i in range(10, 71, 5)) + (0.43,)
PRIMARY_TARGETS = (0.30, 0.43, 0.60)
ARMS = ("nominal", "matched", "perclass", "rcc")
TV_SCREEN = 0.05
GROUP_SCREEN = 0.01


@dataclass
class Benchmark:
    name: str
    scores: np.ndarray
    manifest: pd.DataFrame
    archives: dict
    input_receipt: dict


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_probabilities(path):
    return pd.read_csv(path, float_precision="round_trip").set_index("img_id", verify_integrity=True)


def archive_set(directory, prefixes):
    return {
        arm: [directory / f"{prefix}_s{seed}/sampling_probabilities.csv" for seed in (1, 2, 3)]
        for arm, prefix in prefixes.items()
    }


def load_truck_rare():
    block = HERE / "p1_runs/block_c_bundle"
    lock_path = block / "design/manifest_lock.json"
    lock = json.loads(lock_path.read_text())["manifests"]["block_c_8x_truck_rare"]
    archives = archive_set(
        block / "runs/block_c_8x_truck_rare",
        {"nominal": "C1_global_nom_dro", "matched": "C2_global_match_dro", "perclass": "C3_perclass_dual"},
    )
    nominal = read_probabilities(archives["nominal"][0])
    recipe_path = ROOT / "road_vehicles_4x8_poter/reproduction/source_reconstruction/composite_recipe.csv"
    recipe = pd.read_csv(recipe_path, usecols=[
        "img_id", "y", "group_id", "group_role", "foreground_source_image_id", "background_source_id",
    ]).set_index("img_id", verify_integrity=True)
    ids = lock["train_img_ids"]
    manifest = recipe.loc[ids].copy()
    manifest["conflict"] = manifest.group_role.eq("bias_conflicting")
    nominal = nominal.loc[ids]
    np.testing.assert_array_equal(manifest.group_id, nominal.group_id)
    assert sorted(ids) == sorted(read_probabilities(archives["nominal"][0]).index)
    within_class = nominal.p / nominal.p.groupby(manifest.y).transform("sum")
    mean_one = within_class * manifest.y.map(manifest.y.value_counts())
    # If any raw weight had been clipped, a capped weight would remain >= cap
    # after within-class renormalization. A strictly lower max makes the log invertible.
    assert mean_one.min() > 0 and mean_one.max() < CAP - 1e-8
    config = json.loads(archives["nominal"][0].with_name("config.json").read_text())
    assert config["metadata_sha256"] == lock["worker_metadata_sha256"]
    nominal_temperature = config["ot_summary"]["auto_ess_details"]["shared_temp_mad"]
    scores = -nominal_temperature * np.log(within_class.to_numpy())
    return Benchmark("truck_rare", scores, manifest, archives, {
        "score_source": "log inversion of archived unclipped Nominal probabilities",
        "temperature_units": "approximate MAD units from rounded archived Nominal T",
        "nominal_T_recorded": nominal_temperature,
        "largest_within_class_mean_one_weight": float(mean_one.max()),
        "probabilities_sha256": digest(archives["nominal"][0]),
        "manifest_lock_sha256": digest(lock_path),
        "recipe_sha256": digest(recipe_path),
    })


def load_b2():
    folder = HERE / "extracted/nico_b2_e1"
    protocol = json.loads((folder / "b2_protocol.json").read_text())
    score_path = folder / "b2_ot_scores.npz"
    manifest_path = folder / "b2_manifest.csv"
    assert digest(score_path) == protocol["scores_sha256"]
    assert digest(manifest_path) == protocol["design"]["b2_manifest_sha256"]
    with np.load(score_path) as cache:
        scores, labels, ids = (cache[key] for key in ("f_star", "y_train", "img_ids"))
    manifest = pd.read_csv(manifest_path).set_index("img_id", verify_integrity=True).loc[ids].copy()
    assert manifest.split_name.eq("train").all()
    np.testing.assert_array_equal(manifest.y, labels)
    manifest["conflict"] = manifest.role.eq("C")
    archives = archive_set(folder / "runs", {a: a for a in ARMS[:3]})
    return Benchmark("nico_b2", scores, manifest, archives, {
        "score_source": "original frozen OT scores",
        "scores_sha256": digest(score_path),
        "manifest_sha256": digest(manifest_path),
    })


def tv(left, right):
    return float(0.5 * np.abs(left - right).sum())


def occupancy(probabilities, draws):
    return float(-np.expm1(draws * np.log1p(-probabilities)).sum())


class Sampler:
    def __init__(self, scores, labels):
        self.scores = np.asarray(scores, dtype=float).reshape(-1)
        self.labels = np.asarray(labels)
        assert len(self.scores) == len(self.labels) and np.isfinite(self.scores).all()
        self.classes, self.group_index = np.unique(labels, return_inverse=True)
        self.masks = [self.group_index == i for i in range(len(self.classes))]
        self.counts = np.bincount(self.group_index)
        self.q = np.full(len(self.classes), 1 / len(self.classes))
        self.ceiling = 1 / np.sum(self.q**2 / self.counts)

    def shared(self, temperature):
        probabilities = np.empty(len(self.scores))
        for mask, class_mass in zip(self.masks, self.q):
            weights = _class_weights_from_temp(self.scores[mask], temperature, CAP)
            probabilities[mask] = class_mass * weights / weights.sum()
        return probabilities

    def measures(self, probabilities):
        masses = np.bincount(self.group_index, weights=probabilities)
        np.testing.assert_allclose(masses, self.q, rtol=0, atol=1e-12)
        sum_squared = np.bincount(self.group_index, weights=probabilities**2)
        class_ess = self.q**2 / (self.counts * sum_squared)
        ess = 1 / sum_squared.sum()
        c_ref = 1 / np.sum(self.q / class_ess)
        direct = 1 / np.sum(probabilities**2 / (self.q / self.counts)[self.group_index])
        np.testing.assert_allclose(c_ref, direct, rtol=0, atol=1e-12)
        return ess / len(probabilities), ess / self.ceiling, c_ref, class_ess

    def rcc_curve(self):
        return np.array([self.measures(self.shared(t))[2] for t in T_GRID])

    def rcc(self, target, curve):
        # Search the actual clipped mapping. Report every bracket found on the
        # log grid and use the smallest root if more than one is observed.
        gaps = curve - target
        exact = list(T_GRID[np.abs(gaps) < 1e-12])
        intervals = np.flatnonzero(gaps[1:] * gaps[:-1] < 0)
        roots = exact + [
            brentq(lambda t: self.measures(self.shared(t))[2] - target,
                   T_GRID[i], T_GRID[i + 1], xtol=1e-11)
            for i in intervals
        ]
        temperature = min(roots) if roots else float(T_GRID[np.abs(gaps).argmin()])
        status = "reached" if roots else "closest_grid_fallback"
        return self.shared(temperature), status, temperature, len(roots)

    def baseline(self, arm, target):
        if arm == "perclass":
            weights, diag = compute_auto_ess_weights(self.scores, self.labels, target, CAP)
            entries = list(diag["per_class"].values())
            reached = all(x["target_reached"] for x in entries)
            temperature = {str(int(y)): d["temp_mad"] for y, d in zip(self.classes, entries)}
        else:
            global_target = target if arm == "nominal" else target * self.ceiling / len(self.labels)
            if global_target > self.ceiling / len(self.labels) + 1e-12:
                return None, "algebraically_infeasible", None, None
            weights, diag = compute_global_auto_ess_weights(self.scores, self.labels, global_target, CAP)
            reached = diag["target_reached"]
            temperature = diag["shared_temp_mad"]
        return weights / weights.sum(), "reached" if reached else "solver_fallback", temperature, None


def verify_archived(benchmark, sampler):
    rows = []
    manifest = benchmark.manifest
    for arm, files in benchmark.archives.items():
        expected = sampler.baseline(arm, 0.43)[0]
        for seed, path in enumerate(files, start=1):
            archived = read_probabilities(path)
            assert set(archived.index) == set(manifest.index)
            archived = archived.loc[manifest.index]
            np.testing.assert_array_equal(archived.group_id, manifest.group_id)
            assert abs(archived.p.sum() - 1) < 1e-12
            rows.append(dict(benchmark=benchmark.name, arm=arm, seed=seed,
                             tv=tv(expected, archived.p.to_numpy()),
                             max_abs_p=float(np.max(np.abs(expected - archived.p.to_numpy()))),
                             artifact_sha256=digest(path)))
    assert max(row["tv"] for row in rows) < 1e-6, rows
    return rows


def replication_checks(benchmark, sampler, base_rcc):
    rows = []
    # Replicate each class in turn by 2x and 4x. Fold the probabilities of
    # duplicate rows back to their original image IDs before comparing.
    for label in sampler.classes:
        for copies in (2, 4):
            mask = sampler.labels == label
            original_indices = np.repeat(np.arange(len(mask)), np.where(mask, copies, 1))
            replicated = Sampler(sampler.scores[original_indices], sampler.labels[original_indices])
            old_temperature = base_rcc[2]
            original = sampler.measures(base_rcc[0])
            replicated_at_same_t = replicated.measures(replicated.shared(old_temperature))
            np.testing.assert_allclose(original[2], replicated_at_same_t[2], atol=1e-12, rtol=0)
            np.testing.assert_allclose(original[3], replicated_at_same_t[3], atol=1e-12, rtol=0)
            for arm in ("matched", "perclass", "rcc"):
                if arm == "rcc":
                    recalibrated = replicated.rcc(0.43, replicated.rcc_curve())[0]
                    base = base_rcc[0]
                else:
                    recalibrated = replicated.baseline(arm, 0.43)[0]
                    base = sampler.baseline(arm, 0.43)[0]
                folded = np.bincount(original_indices, weights=recalibrated)
                if arm in ("perclass", "rcc"):
                    assert tv(folded, base) < 1e-6
                rows.append(dict(benchmark=benchmark.name, duplicated_class=int(label), copies=copies,
                                 arm=arm, folded_tv=tv(folded, base),
                                 attainable_at_same_t_before=original[1],
                                 attainable_at_same_t_after=replicated_at_same_t[1],
                                 cref_at_same_t_before=original[2],
                                 cref_at_same_t_after=replicated_at_same_t[2]))
    return rows


def metrics_for(benchmark, sampler, probabilities, arm, target):
    manifest = benchmark.manifest
    ess, normalized, reference, class_ess = sampler.measures(probabilities)
    conflict_mass = float(probabilities[manifest.conflict.to_numpy()].sum())
    residual = ({"nominal": ess, "matched": normalized, "rcc": reference}.get(arm, target) - target)
    if arm == "perclass":
        residual = float(np.max(np.abs(class_ess - target)))
    result = dict(ess_over_n=ess, ess_over_ceiling=normalized, c_ref=reference, residual=residual,
                  min_class_ess=float(class_ess.min()), max_class_ess=float(class_ess.max()),
                  sd_class_ess=float(class_ess.std()),
                  class_ess=json.dumps(dict(zip(sampler.classes.tolist(), class_ess.tolist()))),
                  conflict_mass=conflict_mass, conflict_enrichment=conflict_mass / manifest.conflict.mean(),
                  expected_images=occupancy(probabilities, len(manifest)))
    if "foreground_source_image_id" in manifest:
        for source in ("foreground_source_image_id", "background_source_id"):
            mass = pd.Series(probabilities).groupby(manifest[source].to_numpy()).sum().to_numpy()
            result[f"expected_{source}"] = occupancy(mass, len(manifest))
    return result


def compare(benchmark, target, arm, baseline, rcc):
    groups = benchmark.manifest["group_id"].to_numpy()
    group_differences = np.bincount(groups, weights=(rcc - baseline))
    conflict_difference = float((rcc - baseline)[benchmark.manifest.conflict.to_numpy()].sum())
    image_tv = tv(rcc, baseline)
    group_tv = float(np.abs(group_differences).sum() / 2)
    return dict(benchmark=benchmark.name, target=target, baseline=arm, image_tv=image_tv,
                group_tv=group_tv, largest_group=int(np.argmax(np.abs(group_differences))),
                max_abs_group_mass_change=float(np.max(np.abs(group_differences))),
                conflict_mass_change=conflict_difference,
                expected_images_change=occupancy(rcc, len(groups)) - occupancy(baseline, len(groups)),
                screen_pass=bool(image_tv >= TV_SCREEN or group_tv >= GROUP_SCREEN
                                 or abs(conflict_difference) >= GROUP_SCREEN))


def check_solver_edges():
    labels = np.repeat([0, 1], 64)
    tied = Sampler(np.zeros(len(labels)), labels)
    tied_curve = tied.rcc_curve()
    np.testing.assert_allclose(tied_curve, 1, atol=1e-12, rtol=0)
    assert tied.rcc(0.43, tied_curve)[1] == "closest_grid_fallback"

    scores = np.tile(np.linspace(0, 1, 64), 2)
    clipped = Sampler(scores, labels)
    raw = _class_weights_from_temp(scores[:64], T_GRID[0], clip_cap=None)
    capped = _class_weights_from_temp(scores[:64], T_GRID[0], clip_cap=CAP)
    assert raw.max() > CAP and not np.allclose(raw, capped)
    probabilities, status, _, roots = clipped.rcc(0.43, clipped.rcc_curve())
    assert status == "reached" and roots == 1
    np.testing.assert_allclose(clipped.measures(probabilities)[2], 0.43, atol=1e-10, rtol=0)
    return {"constant_scores_fallback": "passed", "clipping_active": "passed"}


def main():
    metrics, comparisons, parity, replication, stress, vectors = [], [], [], [], [], []
    receipts = {
        "gpu_screen": {"min_image_tv": TV_SCREEN, "min_group_tv_or_conflict_gap": GROUP_SCREEN},
        "solver_edge_checks": check_solver_edges(),
    }
    for benchmark in (load_truck_rare(), load_b2()):
        sampler = Sampler(benchmark.scores, benchmark.manifest.y.to_numpy())
        parity.extend(verify_archived(benchmark, sampler))
        curve = sampler.rcc_curve()
        receipts[benchmark.name] = {
            **benchmark.input_receipt, "counts": sampler.counts.tolist(),
            "c_ref_grid_min": float(curve.min()), "c_ref_grid_max": float(curve.max()),
            "observed_downward_steps_gt_1e_10": int(np.sum(np.diff(curve) < -1e-10)),
        }
        rcc_at_primary = sampler.rcc(0.43, curve)
        replication.extend(replication_checks(benchmark, sampler, rcc_at_primary))
        # Change within-class score spread separately from image-count replication.
        for label in (sampler.classes[sampler.counts.argmin()], sampler.classes[sampler.counts.argmax()]):
            for scale in (0.5, 2.0):
                changed = sampler.scores * np.where(sampler.labels == label, scale, 1)
                stressed = Sampler(changed, sampler.labels)
                p_rcc, status, t, _ = stressed.rcc(0.43, stressed.rcc_curve())
                assert status == "reached"
                for arm in ("matched", "perclass"):
                    row = compare(benchmark, 0.43, arm, stressed.baseline(arm, 0.43)[0], p_rcc)
                    stress.append(dict(**row, perturbed_class=int(label), score_scale=scale, rcc_T=t))
        for target in sorted(TARGETS):
            solutions = {arm: sampler.baseline(arm, target) for arm in ARMS[:3]}
            solutions["rcc"] = sampler.rcc(target, curve)
            result = dict(benchmark=benchmark.name, target=target,
                          img_id=benchmark.manifest.index, group_id=benchmark.manifest.group_id.to_numpy())
            for arm, (probabilities, status, temperature, roots) in solutions.items():
                row = dict(benchmark=benchmark.name, target=target, arm=arm, status=status,
                           temperature=json.dumps(temperature), grid_roots=roots)
                if probabilities is not None:
                    row.update(metrics_for(benchmark, sampler, probabilities, arm, target))
                    if status == "reached":
                        assert abs(row["residual"]) < 1e-5, row
                metrics.append(row)
                result[arm] = probabilities if probabilities is not None else np.nan
            for arm in ARMS[:3]:
                if solutions[arm][1] == "reached" and solutions["rcc"][1] == "reached":
                    comparisons.append(compare(benchmark, target, arm, solutions[arm][0], solutions["rcc"][0]))
            if target in PRIMARY_TARGETS:
                vectors.append(pd.DataFrame(result))
        # Same shared-temperature family: retarget Matched to RCC's attained E/Emax.
        matched_target = sampler.measures(rcc_at_primary[0])[1]
        remapped = sampler.baseline("matched", matched_target)[0]
        remap_tv = tv(remapped, rcc_at_primary[0])
        assert remap_tv < 1e-6
        receipts[benchmark.name].update(remapped_matched_target=matched_target, remapped_matched_tv=remap_tv)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("sampler_metrics", metrics), ("rcc_comparisons", comparisons), ("archive_parity", parity),
        ("replication", replication), ("score_perturbations", stress),
    ]:
        pd.DataFrame(rows).to_csv(OUTPUT / f"{name}.csv", index=False)
    pd.concat(vectors, ignore_index=True).to_csv(OUTPUT / "probabilities_primary_targets.csv", index=False)
    (OUTPUT / "provenance.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    print("Archive replay maximum TV:", max(row["tv"] for row in parity))
    df = pd.DataFrame(comparisons)
    print(df[(df.target.isin(PRIMARY_TARGETS)) & df.baseline.ne("nominal")].to_string(index=False))


if __name__ == "__main__":
    main()
