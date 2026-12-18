import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(r"c:\Users\ADMIN\OneDrive - KonTum01\Desktop\POTER\revision_ot_diagnostics\extracted\nico_b2_e1")
RUNS_DIR = ROOT / "runs"

ARMS = ["nominal", "matched", "perclass"]
SEEDS = [1, 2, 3]


def paired_t_test(diffs):
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 0 else float("inf")
    # exact two-sided p-value for df=2 using analytical formula:
    # for df=2, CDF(t) = 0.5 + t / (2 * sqrt(t^2 + 2))
    df = n - 1
    if df == 2 and math.isfinite(t_stat):
        p_two = 1.0 - abs(t_stat) / math.sqrt(t_stat * t_stat + 2.0)
    else:
        p_two = float("nan")
    return mean, sd, t_stat, p_two


def main():
    # Map group_id -> (class_name, context_name, is_conflict) from b2_manifest.csv
    group_info = {}
    with (ROOT / "b2_manifest.csv").open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        print("b2_manifest columns:", r.fieldnames)
        split_counts = {}
        for row in r:
            sp = row.get("split_name", row.get("split", ""))
            split_counts[sp] = split_counts.get(sp, 0) + 1
            gid = int(row["group_id"])
            if gid not in group_info:
                y = int(row["y"])
                c = int(row["spurious"])
                group_info[gid] = {
                    "y": y,
                    "c": c,
                    "class_name": row.get("class_name", f"y{y}"),
                    "context_name": row.get("context_name", f"c{c}"),
                    "conflict": (y != c),
                }
    print("b2_manifest split counts:", split_counts)

    # Read top-level test_results.csv
    top_test = {}
    with (ROOT / "test_results.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            top_test[(row["arm"], int(row["seed"]))] = row

    manifest_shas = set()
    cache_shas = set()
    max_diff_wga = 0.0
    max_diff_avg = 0.0
    max_diff_w4 = 0.0

    results = {}
    sampling_diag = {}

    for arm in ARMS:
        for seed in SEEDS:
            rdir = RUNS_DIR / f"{arm}_s{seed}"
            cfg = json.loads((rdir / "config.json").read_text(encoding="utf-8"))
            te = json.loads((rdir / "test_eval.json").read_text(encoding="utf-8"))
            vc = json.loads((rdir / "validation_complete.json").read_text(encoding="utf-8"))

            manifest_shas.add(cfg["manifest_sha256"])
            cache_shas.add(cfg["cache_sha256"])

            # Check val.csv rows
            with (rdir / "val.csv").open("r", encoding="utf-8") as f:
                val_rows = list(csv.DictReader(f))
            assert len(val_rows) == 100, f"{arm}_s{seed}: expected 100 epochs in val.csv, got {len(val_rows)}"

            # Independent recomputation from test_predictions.csv
            with (rdir / "test_predictions.csv").open("r", encoding="utf-8") as f:
                pred_rows = list(csv.DictReader(f))
            if arm == "nominal" and seed == 1:
                print("test_predictions columns:", list(pred_rows[0].keys()), "n_rows:", len(pred_rows))
            assert len(pred_rows) == 1800, f"{arm}_s{seed}: expected 1800 test rows, got {len(pred_rows)}"

            grp_corr = {}
            grp_tot = {}
            total_corr = 0
            conf_corr = 0
            conf_tot = 0
            align_corr = 0
            align_tot = 0
            for pr in pred_rows:
                gid = int(pr["group_id"])
                y_true = int(pr["y_true"])
                y_pred = int(pr["y_pred"])
                ok = 1 if y_true == y_pred else 0
                assert (ok == 1) == (pr["correct"].lower() == "true")
                grp_corr[gid] = grp_corr.get(gid, 0) + ok
                grp_tot[gid] = grp_tot.get(gid, 0) + 1
                total_corr += ok
                if group_info[gid]["conflict"]:
                    conf_corr += ok
                    conf_tot += 1
                else:
                    align_corr += ok
                    align_tot += 1

            assert len(grp_tot) == 36 and all(v == 50 for v in grp_tot.values())
            per_grp = [100.0 * grp_corr[g] / grp_tot[g] for g in range(36)]
            rec_avg = 100.0 * total_corr / len(pred_rows)
            rec_wga = min(per_grp)
            rec_wg = per_grp.index(rec_wga)
            rec_w4 = statistics.mean(sorted(per_grp)[:4])
            rec_conf = 100.0 * conf_corr / conf_tot
            rec_align = 100.0 * align_corr / align_tot

            # Compare against test_eval.json & test_results.csv
            max_diff_wga = max(max_diff_wga, abs(rec_wga - float(te["test_wga"])), abs(rec_wga - float(top_test[(arm, seed)]["test_wga"])))
            max_diff_avg = max(max_diff_avg, abs(rec_avg - float(te["test_avg"])), abs(rec_avg - float(top_test[(arm, seed)]["test_avg"])))
            max_diff_w4 = max(max_diff_w4, abs(rec_w4 - float(te["worst4"])), abs(rec_w4 - float(top_test[(arm, seed)]["worst4"])))
            assert rec_wg == int(te["worst_group"])

            results[(arm, seed)] = {
                "best_epoch": int(te["best_epoch"]),
                "val_wga": float(vc["best_val_wga"]) if "best_val_wga" in vc else float(vc.get("val_wga", float("nan"))),
                "test_wga": rec_wga,
                "test_avg": rec_avg,
                "worst4": rec_w4,
                "worst_group": rec_wg,
                "conf_acc": rec_conf,
                "align_acc": rec_align,
                "per_group": per_grp,
            }

            # Sampling probabilities audit (seed 1 per arm, plus verify identical across seeds)
            with (rdir / "sampling_probabilities.csv").open("r", encoding="utf-8") as f:
                sp_rows = list(csv.DictReader(f))
            N = len(sp_rows)
            assert N == 5400
            ps = [float(x["p"]) for x in sp_rows]
            gids = [int(x["group_id"]) for x in sp_rows]
            sum_p = sum(ps)
            ess_global = 1.0 / sum(p * p for p in ps)
            u_img = sum(1.0 - (1.0 - p) ** N for p in ps)
            conf_mass = sum(p for p, g in zip(ps, gids) if group_info[g]["conflict"])
            class_mass = {}
            for p, g in zip(ps, gids):
                y = group_info[g]["y"]
                class_mass[y] = class_mass.get(y, 0.0) + p
            sampling_diag[(arm, seed)] = {
                "sum_p": sum_p,
                "ess_global": ess_global,
                "ess_pct": 100.0 * ess_global / N,
                "u_img": u_img,
                "conf_mass_pct": 100.0 * conf_mass,
                "class_mass": class_mass,
                "max_p": max(ps),
            }

    print("\n=== INTEGRITY AUDIT ===")
    print(f"Unique manifest_sha256: {len(manifest_shas)} -> {manifest_shas}")
    print(f"Unique cache_sha256:    {len(cache_shas)} -> {cache_shas}")
    print(f"Max abs diff (recomputed vs JSON/CSV): WGA={max_diff_wga:.2e}, Avg={max_diff_avg:.2e}, Worst4={max_diff_w4:.2e}")

    print("\n=== SAMPLING DIAGNOSTICS (recomputed from sampling_probabilities.csv) ===")
    for arm in ARMS:
        d = sampling_diag[(arm, 1)]
        print(
            f"{arm:10s} | sum_p={d['sum_p']:.6f} | global_ESS={d['ess_global']:.1f} ({d['ess_pct']:.2f}%) "
            f"| conf_mass={d['conf_mass_pct']:.2f}% | u_img={d['u_img']:.1f}/5400 ({100*d['u_img']/5400:.2f}%) "
            f"| max_p={d['max_p']:.6f} | class_mass={[round(d['class_mass'][y], 4) for y in range(6)]}"
        )

    print("\n=== PER-RUN TEST METRICS (1,800 images = 36 groups x 50) ===")
    for arm in ARMS:
        wgas = [results[(arm, s)]["test_wga"] for s in SEEDS]
        avgs = [results[(arm, s)]["test_avg"] for s in SEEDS]
        w4s = [results[(arm, s)]["worst4"] for s in SEEDS]
        confs = [results[(arm, s)]["conf_acc"] for s in SEEDS]
        for s in SEEDS:
            r = results[(arm, s)]
            gi = group_info[r["worst_group"]]
            print(
                f"{arm:8s} s{s} | ep={r['best_epoch']:2d} | WGA={r['test_wga']:5.2f}% "
                f"(g{r['worst_group']:2d} {gi['class_name']}/{gi['context_name']}) "
                f"| W4={r['worst4']:5.2f}% | Conf={r['conf_acc']:5.2f}% | Avg={r['test_avg']:5.2f}%"
            )
        print(
            f"  -> {arm.upper():8s} MEAN ± SD: "
            f"WGA={statistics.mean(wgas):.2f} ± {statistics.stdev(wgas):.2f}% | "
            f"W4={statistics.mean(w4s):.2f} ± {statistics.stdev(w4s):.2f}% | "
            f"Conf={statistics.mean(confs):.2f} ± {statistics.stdev(confs):.2f}% | "
            f"Avg={statistics.mean(avgs):.2f} ± {statistics.stdev(avgs):.2f}%"
        )

    print("\n=== PAIRED CONTRASTS (df=2, two-sided paired t) ===")
    for label, left, right in [
        ("Matched - Nominal", "matched", "nominal"),
        ("PerClass - Nominal", "perclass", "nominal"),
        ("Matched - PerClass", "matched", "perclass"),
    ]:
        for metric_name, key in [("WGA", "test_wga"), ("Worst4", "worst4"), ("ConfAcc", "conf_acc"), ("Avg", "test_avg")]:
            diffs = [results[(left, s)][key] - results[(right, s)][key] for s in SEEDS]
            m, sd, t_st, p_two = paired_t_test(diffs)
            print(f"{label:20s} | {metric_name:7s}: mean={m:+6.2f} pp (sd={sd:.2f}, per-seed={[round(x,2) for x in diffs]}, t={t_st:.2f}, p={p_two:.4f})")

    print("\n=== WORST GROUPS BREAKDOWN (mean across 3 seeds) ===")
    mean_by_arm = {
        arm: [statistics.mean([results[(arm, s)]["per_group"][g] for s in SEEDS]) for g in range(36)]
        for arm in ARMS
    }
    worst_gids = sorted(range(36), key=lambda g: mean_by_arm["nominal"][g])[:8]
    for g in worst_gids:
        gi = group_info[g]
        n_v = mean_by_arm["nominal"][g]
        m_v = mean_by_arm["matched"][g]
        p_v = mean_by_arm["perclass"][g]
        print(
            f"g{g:2d} ({gi['class_name']:9s}/{gi['context_name']:10s} {'C' if gi['conflict'] else 'A'}): "
            f"nom={n_v:5.2f}% | match={m_v:5.2f}% ({m_v-n_v:+5.2f}) | percls={p_v:5.2f}% ({p_v-n_v:+5.2f})"
        )


if __name__ == "__main__":
    main()
