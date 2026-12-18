"""Preserve the submission baseline, sweep the archived sampler, and replay validation."""
from collections import Counter
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import pandas as pd

from run_audit_a_permutation import (
    ROOT, REV, EVIDENCE, LEDGER, MANIFEST_B2, MANIFEST_RV, align, decompose, file_hash, plt,
)
from run_p0_rcc_gate2_audit import otr, recover_unclipped_f0_from_run

OUT = EVIDENCE / "direction1_optimization"
TARGETS = (.10, .15, .20, .25, .30, .35, .40, .43, .50, .60, .70, .80, .90)
CAP = 20.0
RV_TUNE = REV / "extracted/blockc_temp9"
B2_TUNE = REV / "extracted/nico_b2_e2"
B2_BASE = REV / "extracted/nico_b2_e1"
TRUCK = REV / "p1_runs/block_c_bundle/runs/block_c_8x_truck_rare"
RELEASE_MANIFEST = ROOT / "REPRODUCIBILITY_MANIFEST.json"
EVIDENCE_BASELINE = [LEDGER, EVIDENCE / "unified_claim_audit.json", EVIDENCE / "p1_manifest_lock.json"]
PAPER_BASELINE = [
    ROOT / "paper_ot_diagnostics/main.tex", ROOT / "paper_ot_diagnostics/main.pdf",
    ROOT / "paper_ot_diagnostics/extended.pdf", ROOT / "paper_ot_diagnostics_coreb_overleaf.zip",
    REV / "anonymous_artifact_package.zip",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def sources():
    rv = pd.read_parquet(MANIFEST_RV)
    rv["conflict"] = rv.group_role.eq("bias_conflicting")
    rv["group_name"] = rv.class_name + "/" + rv.background_name
    b2 = pd.read_csv(MANIFEST_B2).rename(columns={"split_name": "split"})
    b2["conflict"] = b2.role.eq("C")
    b2["group_name"] = b2.class_name + "/" + b2.context_name
    rv_run = TRUCK / "C1_global_nom_dro_s1"
    probabilities = pd.read_csv(rv_run / "sampling_probabilities.csv")
    recovered = recover_unclipped_f0_from_run(rv_run, [
        ("matched", TRUCK / "C2_global_match_dro_s1"),
        ("perclass", TRUCK / "C3_perclass_dual_s1"),
        ("fixed_T1", RV_TUNE / "runs/T1_s1"),
    ])
    assert recovered["verification"]["matched"]["tv_dist"] < 1e-8
    assert recovered["verification"]["perclass"]["tv_dist"] < 1e-8
    assert recovered["verification"]["fixed_T1"]["tv_dist"] < 1e-6
    rv_scores = probabilities[["img_id", "group_id"]].assign(f=recovered["f_star"])
    npz = B2_BASE / "b2_ot_scores.npz"
    archive_manifest = B2_BASE / "b2_manifest.csv"
    assert file_hash(archive_manifest) == file_hash(MANIFEST_B2)
    with np.load(npz) as cache:
        b = b2.set_index("img_id", verify_integrity=True).loc[cache["img_ids"]]
        assert b.split.eq("train").all() and np.array_equal(b.y.to_numpy(), cache["y_train"])
        b2_scores = b[["group_id"]].reset_index().assign(f=cache["f_star"])
    return [
        ("Truck-rare", rv_scores, rv, [500,375,125,1000], (1., 2., 4.)),
        ("NICO++ B2", b2_scores, b2, [2400,1200,200,400,400,800], (1., 1.189207115002721, 3.363585661014858)),
    ], recovered["verification"]


def cap_stats(frame, temperature):
    """Count values above the cap immediately before the sampler's clipping step."""
    clipped = 0
    for label, cls in frame.groupby("y"):
        t = temperature[label] if isinstance(temperature, dict) else temperature
        weights = np.exp(-(cls.f.to_numpy()-cls.f.min())/(t+1e-12))
        clipped += int(np.count_nonzero(weights/(weights.mean()+1e-12) > CAP))
    return clipped


def target_weights(f, y, policy, target, ceiling):
    if policy == "RCC":
        return otr.compute_rcc_weights(f, y, target_c_ref=target, clip_cap=CAP)
    if policy == "Per-class":
        return otr.compute_auto_ess_weights(f, y, target_ess_ratio=target, clip_cap=CAP)
    nominal = target * ceiling / len(y) if policy == "Matched" else target
    return otr.compute_global_auto_ess_weights(f, y, target_ess_ratio=nominal, clip_cap=CAP)


def sweep(case, scores, manifest, counts, anchors):
    n = sum(counts)
    label_by_group = manifest[["group_id", "y"]].drop_duplicates().set_index("group_id").y
    class_size = scores.group_id.map(label_by_group).map(dict(enumerate(counts)))
    original = align(scores.assign(p=1 / (len(counts) * class_size)), manifest, n, counts)
    f, y = original.f.to_numpy(), original.y.to_numpy()
    ceiling = len(counts)**2 / np.sum(1 / np.asarray(counts))
    fixed, target_rows, group_tables = [], [], []
    for temp in sorted(set(np.geomspace(1e-3, 100., 81)) | set(anchors)):
        weights, _ = otr.compute_global_auto_ess_weights(f, y, fixed_temperature=temp, clip_cap=CAP)
        frame = original.assign(p=weights/weights.sum())
        stats, _, groups = decompose(frame, n)
        fixed.append(dict(setting=case, temperature=temp, historical_candidate=temp in anchors,
                          n_clipped=cap_stats(frame,temp), **stats))
        group_tables.append(groups.assign(setting=case, policy="fixed_T", temperature=temp))
    endpoint = pd.DataFrame(fixed).iloc[[0, -1]]
    for policy in ("Nominal", "Matched", "RCC", "Per-class"):
        for target in TARGETS:
            weights, solver = target_weights(f,y,policy,target,ceiling)
            frame = original.assign(p=weights/weights.sum())
            stats, classes, groups = decompose(frame,n)
            if policy == "Per-class":
                temperature = {k: v["temp_mad"] for k,v in solver["per_class"].items()}
                achieved = np.nan
                residual = float((classes.relative_class_ess-target).abs().max())
                fallback = ",".join(f"{k}:{v['fallback_reason']}" for k,v in solver["per_class"].items() if v["fallback_reason"])
                reach = ("reached" if residual <= 1e-5 else "class_target_unattained")
            else:
                temperature = solver["shared_temp_mad"]
                metric = {"Nominal":"ess", "Matched":"relative_ess", "RCC":"C_ref"}[policy]
                achieved = stats[metric]/n if policy == "Nominal" else stats[metric]
                residual = abs(achieved-target)
                interval = endpoint[metric].to_numpy() / (n if policy == "Nominal" else 1)
                fallback = solver["fallback_reason"]
                if residual <= 1e-5:
                    reach = "reached"
                elif target < interval[0]:
                    reach = "below_lower_endpoint"
                elif target > interval[1]:
                    reach = "above_upper_endpoint"
                else:
                    reach = "interior_solver_residual"
            shared = temperature if policy != "Per-class" else np.nan
            t_range = list(temperature.values()) if policy == "Per-class" else [temperature]
            target_rows.append(dict(setting=case, policy=policy, requested_target=target,
                                    attained_control_metric=achieved, abs_residual=residual,
                                    status=reach, solver_fallback=fallback, temperature=shared,
                                    min_T=min(t_range), max_T=max(t_range),
                                    n_clipped_from_rounded_T=cap_stats(frame,temperature), **stats))
            group_tables.append(groups.assign(setting=case, policy=policy,
                                              requested_target=target, temperature=shared))
    return pd.DataFrame(fixed), pd.DataFrame(target_rows), pd.concat(group_tables, ignore_index=True)


def replay_log(path, n_groups, per_group, epochs, receipt):
    log = pd.read_csv(path)
    assert sorted(log.epoch.to_list()) == list(range(epochs)), path
    group_cols = [f"val_g{g}" for g in range(n_groups)]
    integer = np.rint(log[group_cols].to_numpy()*per_group/100).astype(int)
    assert np.allclose(integer*100/per_group,log[group_cols],atol=5.1e-5,rtol=0)
    assert (integer >= 0).all() and (integer <= per_group).all()
    log = log.assign(worst=integer.min(axis=1), correct=integer.sum(axis=1))
    assert np.allclose(log.worst*100/per_group,log.val_wga,atol=5.1e-5,rtol=0)
    assert np.allclose(log.correct*100/(n_groups*per_group),log.val_avg,atol=5.1e-5,rtol=0)
    best = log.sort_values(["worst","correct","epoch"],ascending=[False, False, True]).iloc[0]
    wga = 100*best.worst/per_group
    avg = 100*best.correct/(n_groups*per_group)
    assert best.epoch == receipt["best_epoch"] and np.isclose(wga,receipt["val_wga"]), path
    assert np.isclose(avg,receipt["val_avg"]) and receipt["epochs_completed"] == epochs, path
    return dict(best_epoch=int(best.epoch), val_wga=wga, val_avg=avg,
                worst=int(best.worst), correct=int(best.correct),
                epochs_tied_wga=int(log.worst.eq(best.worst).sum()),
                epochs_tied_wga_and_avg=int((log.worst.eq(best.worst)&log.correct.eq(best.correct)).sum()),
                accuracy_step_pp=100/per_group, validation_log_sha256=file_hash(path))


def selection(fixed):
    b2_plan = read_json(B2_TUNE/"b2_protocol.json")
    assert [*b2_plan["arms"]] == ["flat_candidate","sharp_candidate","transfer"]
    specs = [
        ("Truck-rare", RV_TUNE/"runs", dict(T1=1.,T2=2.,T4=4.), TRUCK, "C2_global_match_dro",
         RV_TUNE/"summaries/selected_temperature.json", 32,30,300,
         RV_TUNE/"summaries/temperature_tuning_summary.csv"),
        ("NICO++ B2", B2_TUNE/"runs", {k: v[1] for k,v in b2_plan["arms"].items()}, B2_BASE/"runs", "matched",
         B2_TUNE/"b2_selection.json", 36,10,100,B2_TUNE/"temperature_tuning_summary.csv"),
    ]
    ledger = pd.read_csv(LEDGER)
    p1 = pd.read_csv(EVIDENCE/"p1_verified_summary.csv")
    rows, tables = [], []
    for case, root, candidates, match_root, match, selection_path, groups, m, epochs, ranking_path in specs:
        case_rows = []
        for arm, t in [*candidates.items(), (match, np.nan)]:
            for seed in (1,2,3):
                path = (match_root if arm == match else root) / f"{arm}_s{seed}"
                receipt_path = path / "validation_complete.json"
                if receipt_path.exists():
                    receipt = read_json(receipt_path)
                else:
                    registered = p1.loc[p1.artifact_path.eq(relative(path))]
                    assert len(registered) == 1 and case == "Truck-rare" and arm == match
                    registered = registered.iloc[0]
                    run = pd.read_csv(path/"val.csv").sort_values(["val_wga","val_avg","epoch"],ascending=[False, False, True]).iloc[0]
                    receipt = dict(best_epoch=registered.best_epoch, epochs_completed=registered.epochs_logged,
                                   val_wga=registered.val_wga_pct, val_avg=run.val_avg)
                checked = replay_log(path/"val.csv",groups,m,epochs,receipt)
                case_rows.append(dict(setting=case,arm="Matched" if arm==match else arm,temperature=t,
                                      seed=seed,validation_imgs_per_group=m, **checked))
        df = pd.DataFrame(case_rows)
        rank = df[df.temperature.notna()].groupby(["arm","temperature"],as_index=False).agg(
            worst=("worst","sum"),correct=("correct","sum"),val_wga=("val_wga","mean"),val_avg=("val_avg","mean"))
        rank = rank.sort_values(["worst","correct","temperature"],ascending=[False,False,True])
        archive = pd.read_csv(ranking_path)
        assert np.allclose(rank.temperature,archive.temperature,atol=1e-10,rtol=0)
        assert np.allclose(rank.val_wga,archive.mean_val_wga) and np.allclose(rank.val_avg,archive.mean_val_avg)
        receipt = read_json(selection_path)
        winner = rank.iloc[0]
        assert np.isclose(winner.temperature,receipt["temperature"])
        rank["selection_rank"] = np.arange(1,len(rank)+1)
        rank["selected"] = rank.selection_rank.eq(1)
        rank["endpoint"] = rank.temperature.isin([rank.temperature.min(),rank.temperature.max()])
        test_rows = ledger[ledger.artifact_path.isin(
            [relative(root/f"{arm}_s{s}") for arm in candidates for s in (1,2,3)]
            + [relative(match_root/f"{match}_s{s}") for s in (1,2,3)])].copy()
        test_rows["arm"] = test_rows.artifact_path.str.rsplit("/",n=1).str[-1].str.rsplit("_s",n=1).str[0].replace(match,"Matched")
        test_rows = test_rows[test_rows.eval_scope.eq("test_evaluated")]
        means = test_rows.groupby("arm").recomp_wga_pct.mean()
        match_val = df[df.arm.eq("Matched")]
        rank = pd.concat([rank,pd.DataFrame([dict(arm="Matched",val_wga=match_val.val_wga.mean(),val_avg=match_val.val_avg.mean())])],ignore_index=True)
        rank["test_wga_pct"] = rank.arm.map(means)
        rank["relative_ess"] = rank.temperature.map(fixed[fixed.setting.eq(case)].set_index("temperature").relative_ess)
        rank.loc[rank.arm.eq("Matched"),"relative_ess"] = .43
        tables.append(rank.assign(setting=case))
        rows.extend(case_rows)
    return pd.DataFrame(rows),pd.concat(tables,ignore_index=True)


def figure(fixed):
    fig, axes = plt.subplots(3,2,figsize=(10,8),layout="constrained",sharex=True)
    for j, (case, sub) in enumerate(fixed.groupby("setting",sort=False)):
        axes[0,j].set_title(case)
        for i,(column,label,color) in enumerate([
            ("relative_ess","Fraction of attainable ESS (%)","#176a83"),
            ("conflict_mass","Conflict-group draw mass (%)","#ad4229"),
            ("expected_images","Expected distinct images / N (%)","#2d7556"),
        ]):
            ax=axes[i,j]
            values = sub[column]*100/(sub.n if i==2 else 1)
            ax.plot(sub.temperature,values,color=color,lw=2)
            a = sub.historical_candidate
            ax.scatter(sub.loc[a,"temperature"],values[a],color=color,s=26,zorder=3)
            ax.set(xscale="log",ylabel=label if j==0 else None)
            ax.grid(alpha=.2)
    fig.suptitle("Capped OT sampler on frozen scores",fontweight="bold",fontsize=15)
    fig.supxlabel("Shared temperature T (log scale)\nDots mark historically trained fixed-temperature candidates.",fontsize=10)
    fig.savefig(OUT/"temperature_path.png",dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    release = read_json(RELEASE_MANIFEST) if RELEASE_MANIFEST.is_file() else None
    protected = [*EVIDENCE_BASELINE, RELEASE_MANIFEST] if release else [*EVIDENCE_BASELINE, *PAPER_BASELINE]
    before = {relative(p):file_hash(p) for p in protected}
    ledger = pd.read_csv(LEDGER)
    assert ledger.run_id.is_unique and Counter(ledger.eval_scope) == {"test_evaluated":243,"validation_only":9}
    all_sources, recovery = sources()
    results = [sweep(*setting) for setting in all_sources]
    fixed, targets, by_group = [pd.concat(x,ignore_index=True) for x in zip(*results)]
    validation, ranking = selection(fixed)
    assert len(validation)==24 and len(targets)==104 and not targets.status.eq("interior_solver_residual").any()
    for name,frame in dict(temperature_path=fixed,target_feasibility=targets,temperature_group_metrics=by_group,
                           validation_replay=validation,temperature_selection=ranking).items():
        frame.to_csv(OUT/f"{name}.csv",index=False)
    figure(fixed)
    assert before == {relative(p):file_hash(p) for p in protected}
    revision = release["source_revision"] if release else subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    baseline = dict(git_commit=revision,
                    python=platform.python_version(), base_hashes=before, ledger_rows=len(ledger),
                    ledger_scope=dict(Counter(ledger.eval_scope)), unchanged_during_audit=True,
                    scores={relative(p):file_hash(p) for p in [MANIFEST_RV,MANIFEST_B2,B2_BASE/"b2_ot_scores.npz",
                           TRUCK/"C1_global_nom_dro_s1/sampling_probabilities.csv",
                           TRUCK/"C1_global_nom_dro_s1/config.json"]},
                    truck_score_recovery_tv=recovery)
    (OUT/"baseline_manifest.json").write_text(json.dumps(baseline,indent=2)+"\n",encoding="utf-8")
    print(targets.groupby(["setting","policy","status"]).size().to_string())
    print(ranking[["setting","arm","temperature","val_wga","test_wga_pct","relative_ess"]].to_string(index=False))


if __name__ == "__main__":
    main()
