"""Audit saved class-balanced OT probabilities and a conditional permutation null."""
from hashlib import sha256
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "revision_ot_diagnostics"
EVIDENCE = REV / "evidence"
OUT = EVIDENCE / "audit_a_permutation"
MANIFEST_RV = ROOT / "data/roadvehicles/data/final_dataset/composite_manifest.parquet"
MANIFEST_B2 = REV / "extracted/nico_b2_e2/b2_manifest.csv"
RCC = EVIDENCE / "rcc_p0/probabilities_primary_targets.csv"
LEDGER = EVIDENCE / "unified_run_ledger.csv"
ARMS = ("Nominal", "Matched", "Per-class", "RCC")
SOURCES = {"foreground": "foreground_source_image_id", "background": "background_source_id"}
N_PERM = 1000
RNG_SEEDS = {"Truck-rare": 926043, "NICO++ B2": 926044}
TOL = 1e-10


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def occupancy(p, draws):
    with np.errstate(divide="ignore"):
        return float(-np.expm1(draws * np.log1p(-np.asarray(p))).sum())


def same_ess_comparison(summaries, groups):
    comparisons = []
    for setting, rows in summaries.groupby("setting", sort=False):
        matched, per_class = rows.set_index("arm").loc[["Matched", "Per-class"]].itertuples()
        assert np.allclose([matched.relative_ess, per_class.relative_ess], .43, atol=1e-7, rtol=0)
        masses = groups.loc[groups.setting.eq(setting)].pivot(
            index="group_id", columns="arm", values="global_mass")
        distance = .5 * (masses["Matched"] - masses["Per-class"]).abs().sum()
        comparisons.append(dict(
            setting=setting, matched_relative_ess=matched.relative_ess,
            per_class_relative_ess=per_class.relative_ess, group_tv_pp=100 * distance,
            matched_conflict_mass_pct=100 * matched.conflict_mass,
            per_class_conflict_mass_pct=100 * per_class.conflict_mass,
            matched_wga_pct=matched.test_wga_pct, per_class_wga_pct=per_class.test_wga_pct,
        ))
    return pd.DataFrame(comparisons)


def saved_runs(ledger, prefix, manifest, test_count):
    run_ids = [f"{prefix}_s{seed}" for seed in (1, 2, 3)]
    weights, outcomes, runs = [], [], []
    truth = manifest.loc[manifest.split.eq("test"), ["img_id", "y", "group_id"]]
    assert len(truth) == test_count
    for run_id in run_ids:
        row = ledger.loc[run_id]
        assert row.eval_scope == "test_evaluated" and row.dro_rho == 0.5
        folder = ROOT / row.artifact_path
        prob_path = folder / "sampling_probabilities.csv"
        pred_path = folder / "test_predictions.csv"
        prob_hash = file_hash(prob_path)
        pred_hash = file_hash(pred_path)
        assert prob_hash == row.prob_sha256 and pred_hash == row.pred_sha256
        weights.append(pd.read_csv(prob_path, float_precision="round_trip").sort_values("img_id").reset_index(drop=True))
        pred = pd.read_csv(pred_path).merge(truth, on="img_id", validate="one_to_one")
        assert len(pred) == test_count
        assert pred.y.eq(pred.y_true).all() and pred.group_id_x.eq(pred.group_id_y).all()
        assert pred.correct.eq(pred.y_pred.eq(pred.y_true)).all()
        acc = 100 * pred.groupby("group_id_y").correct.mean()
        assert np.isclose(acc.min(), row.recomp_wga_pct, atol=1e-9, rtol=0)
        assert np.isclose(100 * pred.correct.mean(), row.recomp_avg_pct, atol=1e-9, rtol=0)
        outcomes.append(acc.rename(run_id))
        runs.append(dict(run_id=run_id, seed=int(row.seed), probability_sha256=prob_hash,
                         prediction_sha256=pred_hash, test_wga_pct=acc.min(),
                         test_avg_pct=100 * pred.correct.mean()))
    assert all(weights[0].equals(other) for other in weights[1:]), prefix
    return weights[0], pd.concat(outcomes, axis=1).mean(axis=1), runs


def align(weights, manifest, n, class_counts):
    assert weights.img_id.is_unique and n == len(weights)
    frame = weights.merge(manifest.loc[manifest.split.eq("train")],
                          on=["img_id", "group_id"], validate="one_to_one")
    assert len(frame) == n and frame.groupby("y").size().tolist() == class_counts
    assert frame.p.between(0, 1).all() and np.isclose(frame.p.sum(), 1, atol=TOL, rtol=0)
    assert np.allclose(frame.groupby("y").p.sum(), 1 / len(class_counts), atol=TOL, rtol=0)
    assert frame.groupby("group_id").y.nunique().eq(1).all()
    return frame.sort_values("img_id").reset_index(drop=True)


def source_metrics(frame, draws):
    output = {}
    for source, column in SOURCES.items():
        if column in frame:
            assert frame[column].notna().all()
            masses = frame.groupby(column).p.sum()
            output[f"{source}_sources_available"] = len(masses)
            output[f"expected_{source}_sources"] = occupancy(masses, draws)
    return output


def decompose(frame, draws):
    groups = []
    classes = []
    for y, cls in frame.groupby("y", sort=True):
        q = cls.p.sum()
        n = len(cls)
        e = q**2 / (n * cls.p.pow(2).sum())
        for group, sub in cls.groupby("group_id", sort=True):
            mass = sub.p.sum()
            r = mass / q
            pi = len(sub) / n
            relative_ess = 1 / (len(sub) * (sub.p / mass).pow(2).sum()) if mass else np.nan
            b = (r - pi)**2 / pi
            w = n * ((sub.p - mass / len(sub)) / q).pow(2).sum()
            u = occupancy(sub.p, draws)
            sources = source_metrics(sub, draws)
            for source in SOURCES:
                field = f"expected_{source}_sources"
                if field in sources:
                    assert sources[field] <= min(u, draws * mass, sources[f"{source}_sources_available"]) + TOL
            assert sub.conflict.nunique() == sub.group_name.nunique() == 1
            sorted_p = np.sort(cls.p.to_numpy())
            groups.append(dict(y=y, class_name=cls.class_name.iat[0], group_id=group,
                               group_name=sub.group_name.iat[0], conflict=bool(sub.conflict.iat[0]),
                               n=len(sub), within_class_prevalence=pi, within_class_mass=r,
                               global_mass=mass, enrichment=r/pi, relative_group_ess=relative_ess,
                               expected_draws=draws*mass, expected_images=u, B=b, W=w,
                               min_permuted_mass=sorted_p[:len(sub)].sum(),
                               max_permuted_mass=sorted_p[-len(sub):].sum(), **sources))
        cells = [g for g in groups if g["y"] == y]
        b, w = (sum(g[term] for g in cells) for term in ("B", "W"))
        residual = b + w - (1/e - 1)
        assert abs(residual) < TOL and min(b, w) > -TOL
        classes.append(dict(y=y, class_name=cls.class_name.iat[0], n=n, q=q,
                            relative_class_ess=e, B=b, W=w, residual=residual))
    c = pd.DataFrame(classes)
    a = c.q.pow(2) / c.n
    ceiling = 1 / a.sum()
    a = a / a.sum()
    e = 1 / frame.p.pow(2).sum()
    relative = e / ceiling
    p0 = frame.y.map(c.set_index("y").q / c.set_index("y").n)
    ref = 1 / ((frame.p**2 / p0).sum())
    bq, wq = (float((c.q * c[t]).sum()) for t in ("B", "W"))
    ba, wa = (float((a * c[t]).sum()) for t in ("B", "W"))
    assert abs(bq+wq - (1/ref-1)) < TOL
    assert abs(ba+wa - (1/relative-1)) < TOL
    return dict(n=len(frame), draws=draws, ess=e, ess_ceiling=ceiling, relative_ess=relative,
                C_ref=ref, B_q=bq, W_q=wq, B_a=ba, W_a=wa,
                conflict_mass=frame.loc[frame.conflict, "p"].sum(),
                expected_images=occupancy(frame.p, draws), **source_metrics(frame, draws)), c, pd.DataFrame(groups)


def permute(frame, draws, seed, observed, summary):
    """Permute final weights within classes with shared permutations across sampler arms."""
    rng = np.random.default_rng(seed)
    p = frame.p.to_numpy()
    mask = frame.conflict.to_numpy()
    classes = [np.asarray(idx) for idx in frame.groupby("y", sort=True).indices.values()]
    values = np.empty(N_PERM)
    max_ess_error = 0.0
    max_coverage_error = 0.0
    for i in range(N_PERM):
        permuted = p.copy()
        for idx in classes:
            permuted[idx] = p[rng.permutation(idx)]
        values[i] = permuted[mask].sum()
        if i in (0, N_PERM // 2, N_PERM - 1):
            for idx in classes:
                assert np.array_equal(np.sort(p[idx]), np.sort(permuted[idx]))
            max_ess_error = max(max_ess_error, abs(summary["ess"] - 1 / np.square(permuted).sum()))
            max_coverage_error = max(max_coverage_error, abs(summary["expected_images"] - occupancy(permuted, draws)))
    assert max_ess_error < TOL and max_coverage_error < TOL
    expected = sum(p[idx].sum() * mask[idx].mean() for idx in classes)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return dict(seed=seed, permutations=N_PERM, observed=observed, exact_null_mean=expected,
                null_mean=values.mean(), null_sd=values.std(ddof=1), null_q025=lo,
                null_q975=hi, observed_minus_null_pp=100*(observed-expected),
                exceedances=int((values >= observed).sum()),
                upper_tail_fraction=(1+(values >= observed).sum())/(N_PERM+1),
                max_checked_ess_error=max_ess_error, max_checked_coverage_error=max_coverage_error), values


def figures(summaries, nulls, deltas):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained")
    positions = np.arange(len(ARMS))
    for j, case in enumerate(RNG_SEEDS):
        s = summaries[summaries.setting.eq(case)].set_index("arm").loc[list(ARMS)]
        n = nulls[nulls.setting.eq(case)].set_index("arm").loc[list(ARMS)]
        ax = axes[0, j]
        ax.bar(positions, s.B_q, color="#176a83", label="Between groups")
        ax.bar(positions, s.W_q, bottom=s.B_q, color="#a5cdd9", label="Within groups")
        ax.set(title=case, xticks=positions, xticklabels=ARMS,
               ylabel=r"Concentration ($1/C_{\mathrm{ref}}-1$)", ylim=(0, 1.61))
        ax.grid(axis="y", alpha=.2)
        if j == 0:
            ax.legend(loc="upper left", frameon=False, fontsize=9)
        ax = axes[1, j]
        for x, row in enumerate(n.itertuples()):
            ax.plot(100*np.array([row.null_q025, row.null_q975]), [x, x], lw=4, color="#a5cdd9",
                    label="Central 95% of permutations" if x == 0 else None)
        ax.scatter(100*n.exact_null_mean, positions, marker="|", color="#176a83", s=130, label="Null mean")
        ax.scatter(100*n.observed, positions, color="#ad4229", zorder=3, label="Saved OT")
        ax.set(yticks=positions, yticklabels=ARMS, xlabel="Draw probability assigned to conflict groups (%)",
               ylim=(3.5, -.55))
        ax.set_xlim(0, 105*n.observed.max())
        ax.grid(axis="x", alpha=.2)
        if j == 1:
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Where class-balanced OT puts its draws", fontsize=16, fontweight="bold")
    fig.savefig(OUT / "allocation_and_permutation.png", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for ax, case in zip(axes, RNG_SEEDS):
        d = deltas[deltas.setting.eq(case)]
        ax.axhline(0, lw=.7, color="#555555")
        ax.axvline(0, lw=.7, color="#555555")
        for conflict, cells in d.groupby("conflict"):
            ax.scatter(cells.delta_global_mass_pp, cells.delta_test_accuracy_pp,
                       label="Conflict" if conflict else "Other groups",
                       color="#ad4229" if conflict else "#176a83", alpha=.8, s=32)
        ax.set(title=case, xlabel="Change in group draw probability (pp)")
        ax.grid(alpha=.14)
    axes[0].set_ylabel("Change in mean test accuracy (pp)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Matched minus Nominal, one point per group", fontsize=15, fontweight="bold")
    fig.savefig(OUT / "group_changes.png", dpi=240)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rv = pd.read_parquet(MANIFEST_RV)
    rv["conflict"] = rv.group_role.eq("bias_conflicting")
    rv["group_name"] = rv.class_name + "/" + rv.background_name
    b2 = pd.read_csv(MANIFEST_B2).rename(columns={"split_name": "split"})
    b2["conflict"] = b2.role.eq("C")
    b2["group_name"] = b2.class_name + "/" + b2.context_name
    cases = [
        ("Truck-rare", "truck_rare", rv, [500,375,125,1000], 2880,
         "p1/block_c_8x_truck_rare/", ["C1_global_nom_dro", "C2_global_match_dro", "C3_perclass_dual"]),
        ("NICO++ B2", "nico_b2", b2, [2400,1200,200,400,400,800], 1800,
         "e1_nico_b2/", ["nominal", "matched", "perclass"]),
    ]
    ledger = pd.read_csv(LEDGER).set_index("run_id", verify_integrity=True)
    p0 = pd.read_csv(RCC, float_precision="round_trip")
    summaries, class_tables, group_tables, nulls, samples, run_links, delta_tables = ([] for _ in range(7))
    for case, key, manifest, class_counts, test_count, prefix, methods in cases:
        reference_ids = None
        n = sum(class_counts)
        cache = p0[p0.benchmark.eq(key) & p0.target.eq(.43)].sort_values("img_id").reset_index(drop=True)
        case_groups = []
        for arm, method in zip(ARMS, [*methods, None]):
            if method:
                w, acc, runs = saved_runs(ledger, prefix+method, manifest, test_count)
                p0_column = {"Nominal": "nominal", "Matched": "matched", "Per-class": "perclass"}[arm]
                parity = w.merge(cache[["img_id", "group_id", p0_column]], on=["img_id", "group_id"], validate="one_to_one")
                assert len(parity) == n and (parity.p - parity[p0_column]).abs().sum()/2 < 1e-8
            else:
                w = cache[["img_id","group_id","rcc"]].rename(columns={"rcc":"p"})
                acc, runs = None, []
            aligned = align(w, manifest, n, class_counts)
            sample_ids = aligned[["img_id", "group_id"]]
            if reference_ids is None:
                reference_ids = sample_ids
            assert reference_ids.equals(sample_ids)
            metrics, classes, groups = decompose(aligned, n)
            weight_hash = sha256(aligned[["img_id", "group_id"]].to_numpy(dtype="<i8").tobytes()
                                 + aligned.p.to_numpy(dtype="<f8").tobytes()).hexdigest()
            for run in runs:
                run_links.append(dict(setting=case, arm=arm, weight_hash=weight_hash, **run))
            if acc is not None:
                assert set(groups.group_id) == set(acc.index)
                groups["test_accuracy_pct"] = groups.group_id.map(acc)
            tag = dict(setting=case, arm=arm)
            summaries.append(dict(**tag, **metrics, weight_hash=weight_hash, training_seeds=len(runs),
                                  test_wga_pct=np.mean([r["test_wga_pct"] for r in runs]) if runs else np.nan,
                                  test_avg_pct=np.mean([r["test_avg_pct"] for r in runs]) if runs else np.nan))
            class_tables.append(classes.assign(**tag))
            group_tables.append(groups.assign(**tag))
            case_groups.append(groups.set_index("group_id"))
            result, values = permute(aligned, n, RNG_SEEDS[case], metrics["conflict_mass"], metrics)
            nulls.append(dict(**tag, **result))
            samples.append(pd.DataFrame(dict(**tag, permutation=np.arange(1,N_PERM+1), conflict_mass=values)))
        before, after = case_groups[:2]
        delta = before[["y","group_name","conflict"]].copy()
        delta["delta_global_mass_pp"] = 100 * (after.global_mass-before.global_mass)
        delta["delta_expected_images"] = after.expected_images-before.expected_images
        delta["delta_test_accuracy_pp"] = after.test_accuracy_pct-before.test_accuracy_pct
        delta_tables.append(delta.reset_index().assign(setting=case))
    summaries = pd.DataFrame(summaries)
    nulls = pd.DataFrame(nulls)
    deltas = pd.concat(delta_tables, ignore_index=True)
    assert summaries.weight_hash.is_unique
    assert len(run_links) == 18 and len(nulls) == 8 and len(deltas) == 68
    report = summaries[["setting", "arm", "B_q", "W_q", "B_a", "W_a", "relative_ess",
                        "C_ref", "expected_images", "test_wga_pct"]].merge(
        nulls[["setting", "arm", "observed", "exact_null_mean", "null_q025", "null_q975",
               "observed_minus_null_pp", "exceedances", "permutations"]],
        on=["setting", "arm"], validate="one_to_one")
    for column in ["relative_ess", "C_ref", "observed", "exact_null_mean", "null_q025", "null_q975"]:
        report[column] *= 100
    report = report.rename(columns={
        "relative_ess": "relative_ess_pct", "C_ref": "C_ref_pct", "observed": "observed_conflict_mass_pct",
        "exact_null_mean": "null_conflict_mass_mean_pct", "null_q025": "null_conflict_mass_q025_pct",
        "null_q975": "null_conflict_mass_q975_pct",
    }).round(4)
    all_groups = pd.concat(group_tables, ignore_index=True)
    outputs = {
        "report_table": report, "sampler_metrics": summaries,
        "class_metrics": pd.concat(class_tables, ignore_index=True),
        "group_metrics": all_groups, "group_changes": deltas,
        "same_ess_comparison": same_ess_comparison(summaries, all_groups),
        "permutation_summary": nulls, "permutation_draws": pd.concat(samples, ignore_index=True),
        "run_links": pd.DataFrame(run_links),
    }
    for name, table in outputs.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    (OUT/"audit_status.json").write_text(json.dumps(dict(
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        inputs={p.relative_to(ROOT).as_posix(): file_hash(p) for p in [MANIFEST_RV, MANIFEST_B2, RCC, LEDGER]},
        audit_script_sha256=file_hash(Path(__file__)),
        analytical_identity_absolute_tolerance=TOL,
        meaning_of_draws="IID replacement draws equal to train inventory",
        permutations_per_vector=N_PERM, seeds=RNG_SEEDS,
        training_runs_linked=len(run_links), unique_weight_vectors=len(summaries),
        source_coverage_unavailable=["NICO++ B2"],
        status="passed"), indent=2)+"\n", encoding="utf-8")
    figures(summaries, nulls, deltas)
    print(summaries[["setting","arm","B_q","W_q","relative_ess","conflict_mass","expected_images","test_wga_pct"]].to_string(index=False))
    print(nulls[["setting","arm","exact_null_mean","null_q025","null_q975","observed_minus_null_pp","exceedances"]].to_string(index=False))


if __name__ == "__main__":
    main()
