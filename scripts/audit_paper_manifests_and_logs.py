"""Phase 0 Comprehensive Audit (P0.1, P0.2, P1.1, P1.6):
- Exact manifest, Bayes ceiling, source reuse, and cross-split disjointness audit on composite_manifest.parquet & metadata.csv
  for BOTH Matrix C-Moderate and canonical Matrix C-Hard (verified SHA-256).
- Exact metric recomputation from saved test_eval.json logs across RoadVehicles Hard, Moderate, and Waterbirds
  (mean-of-WGA vs WGA-of-mean, 31/32 groups check, precision/recall/confusion, paired contrasts + 95% CI, 2x2 interaction).
- True offline group statistics (q_g, ESS_g, exact 1/ESS_y decomposition, proxy_y, expected batch count, P(empty batch),
  expected distinct images/epoch) computed on frozen FP32 ResNet-50 features for RV Moderate, RV Hard, and Waterbirds.
"""
import hashlib, io, json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "dual_chi2"
sys.path.insert(0, str(REPO / "baselines" / "poter"))
import ot_reweight

CLASSES = ("car", "motorcycle", "truck", "bicycle")
BACKGROUNDS = ("highway", "parking_lot", "downtown", "bridge", "construction_site", "desert_road", "park", "forest_path")
ROLES_FLAT = [
    "A","A","A","N","C","N","C","C",
    "A","C","A","A","C","N","N","C",
    "A","C","N","A","A","N","C","C",
    "C","C","N","C","C","C","A","A",
]
HARD_COUNTS = [
    [240, 500, 190, 20, 10, 20, 10, 10],
    [60, 10, 520, 350, 10, 20, 20, 10],
    [350, 10, 20, 50, 530, 20, 10, 10],
    [10, 10, 20, 10, 10, 10, 465, 465],
]
EXPECTED_HARD_SHA = "42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216"


def build_hard_df(df_mod: pd.DataFrame) -> tuple:
    rng = np.random.default_rng(2026)
    parts = []
    tr = df_mod[df_mod["split"] == 0]
    for y in range(4):
        for b in range(8):
            sub = tr[(tr["y"] == y) & (tr["place"] == b)].sort_values("img_id")
            idx = rng.choice(len(sub), size=HARD_COUNTS[y][b], replace=False)
            parts.append(sub.iloc[np.sort(idx)])
    parts.append(df_mod[df_mod["split"] != 0])
    df_hard = pd.concat(parts, ignore_index=True).sort_values("img_id").reset_index(drop=True)
    buf = io.BytesIO()
    df_hard.to_csv(buf, index=False, lineterminator="\n")
    sha = hashlib.sha256(buf.getvalue()).hexdigest()
    assert sha == EXPECTED_HARD_SHA, f"Hard SHA mismatch: {sha}"
    return df_hard, sha


def audit_p01():
    print("=" * 72)
    print("P0.1: MANIFEST, BAYES CEILING, SOURCE REUSE & SPLIT DISJOINTNESS AUDIT")
    print("=" * 72)
    rv_dir = REPO / "data" / "roadvehicles" / "data" / "final_dataset"
    df_mod = pd.read_csv(rv_dir / "metadata.csv")
    df_cm = pd.read_parquet(rv_dir / "composite_manifest.parquet")
    df_ref = pd.read_csv(rv_dir / "reference_manifest.csv")
    df_hard, hard_sha = build_hard_df(df_mod)
    print(f"Verified canonical Hard SHA-256: {hard_sha} (rows={len(df_hard)})")
    print(f"Reference manifest rows: {len(df_ref)} (val split total={int((df_mod['split']==1).sum())})")

    # Check reference membership is strictly a subset of val (split==1) and disjoint from train/test
    ref_ids = set(df_ref["img_id"]) if "img_id" in df_ref.columns else set()
    val_ids = set(df_mod[df_mod["split"] == 1]["img_id"])
    tr_ids = set(df_mod[df_mod["split"] == 0]["img_id"])
    te_ids = set(df_mod[df_mod["split"] == 2]["img_id"])
    if ref_ids:
        print(f"Reference subset of Val: {ref_ids.issubset(val_ids)} | ref&tr={len(ref_ids & tr_ids)} | ref&te={len(ref_ids & te_ids)}")

    # Audit composite_manifest.parquet for exact source disjointness & reuse
    print("\n--- Composite Manifest Source Disjointness (All 12,000 images) ---")
    s_tr = df_cm[df_cm["split_id"] == 0]
    s_va = df_cm[df_cm["split_id"] == 1]
    s_te = df_cm[df_cm["split_id"] == 2]
    disjoint = {}
    for col in ["img_id", "candidate_id", "output_sha256", "foreground_source_image_id", "foreground_instance_id", "background_source_id"]:
        a, b, c = set(s_tr[col]), set(s_va[col]), set(s_te[col])
        disjoint[col] = {
            "unique_tr": len(a), "unique_va": len(b), "unique_te": len(c),
            "tr_va": len(a & b), "tr_te": len(a & c), "va_te": len(b & c),
        }
        print(f"  {col:28s}: uniq=({len(a):5d},{len(b):4d},{len(c):4d}) | overlaps=({len(a&b)},{len(a&c)},{len(b&c)})")

    # Pair uniqueness across all 12,000 images
    pairs_all = list(zip(df_cm["foreground_instance_id"], df_cm["background_source_id"]))
    pairs_src = list(zip(df_cm["foreground_source_image_id"], df_cm["background_source_id"]))
    print(f"  Unique (fg_instance, bg_source) pairs: {len(set(pairs_all))}/{len(pairs_all)}")
    print(f"  Unique (fg_src_img,  bg_source) pairs: {len(set(pairs_src))}/{len(pairs_src)}")

    # Source reuse stats in Moderate Train vs Hard Train vs Val vs Test
    hard_tr_ids = set(df_hard[df_hard["split"] == 0]["img_id"])
    s_hard_tr = s_tr[s_tr["img_id"].isin(hard_tr_ids)]
    reuse = {}
    for tag, sub in [("Mod_Train(7200)", s_tr), ("Hard_Train(4000)", s_hard_tr), ("Val(1920)", s_va), ("Test(2880)", s_te)]:
        fg_cnt = sub["foreground_instance_id"].value_counts()
        fg_img_cnt = sub["foreground_source_image_id"].value_counts()
        bg_cnt = sub["background_source_id"].value_counts()
        # Per-group min/max unique FG and BG
        g_fg_min = int(sub.groupby("group_id")["foreground_instance_id"].nunique().min())
        g_bg_min = int(sub.groupby("group_id")["background_source_id"].nunique().min())
        reuse[tag] = {
            "n_composites": len(sub),
            "unique_fg_instances": len(fg_cnt),
            "unique_fg_source_imgs": len(fg_img_cnt),
            "unique_bg_sources": len(bg_cnt),
            "fg_inst_reuse_mean": round(float(fg_cnt.mean()), 2),
            "fg_inst_reuse_max": int(fg_cnt.max()),
            "bg_reuse_mean": round(float(bg_cnt.mean()), 2),
            "bg_reuse_max": int(bg_cnt.max()),
            "min_unique_fg_per_group": g_fg_min,
            "min_unique_bg_per_group": g_bg_min,
        }
        print(f"  Reuse {tag:17s}: FG_inst={len(fg_cnt):4d} (mean {fg_cnt.mean():.2f}x, max {fg_cnt.max()}x) | FG_img={len(fg_img_cnt):4d} | BG={len(bg_cnt):5d} (mean {bg_cnt.mean():.2f}x, max {bg_cnt.max()}x) | min_uniq_per_grp=(FG {g_fg_min}, BG {g_bg_min})")

    # Exact matrices & Bayes ceilings
    def mat_stats(name, df):
        tr = df[df["split"] == 0]
        mat = np.zeros((4, 8), dtype=int)
        for y in range(4):
            for b in range(8):
                mat[y, b] = int(((tr["y"] == y) & (tr["place"] == b)).sum())
        N = int(mat.sum())
        cmax = mat.max(axis=0)
        ceil = 100.0 * float(cmax.sum()) / N
        c_unions = []
        c_cells_per_cls = []
        for y in range(4):
            cu = sum(int(mat[y, b]) for b in range(8) if ROLES_FLAT[y * 8 + b] == "C")
            nc = sum(1 for b in range(8) if ROLES_FLAT[y * 8 + b] == "C")
            c_unions.append(cu)
            c_cells_per_cls.append(nc)
        print(f"\n  Matrix {name}: N={N}, ceiling={ceil:.4f}%, col_max={cmax.tolist()}")
        for y in range(4):
            print(f"    {CLASSES[y]:10s}: {mat[y].tolist()} | sum={int(mat[y].sum())} | C_cells={c_cells_per_cls[y]} | C_union={c_unions[y]} ({100*c_unions[y]/mat[y].sum():.2f}%)")
        return {"N": N, "matrix": mat.tolist(), "col_max": cmax.tolist(), "bayes_ceiling_pct": round(ceil, 4), "c_unions": c_unions}

    m_mod = mat_stats("Moderate", df_mod)
    m_hard = mat_stats("Hard", df_hard)
    return {"hard_sha256": hard_sha, "disjoint": disjoint, "reuse": reuse, "moderate": m_mod, "hard": m_hard}, df_mod, df_hard


def audit_p02_and_p16():
    print("\n" + "=" * 72)
    print("P0.2 & P1.6: EXACT LOG METRIC AUDIT, AGGREGATION & PAIRED CIs")
    print("=" * 72)
    groups = {
        "Hard_ERM": [REPO / f"results/matrix_c_hard/exact_matrix_c_300ep/erm_s{s}/test_eval.json" for s in (1,2,3)],
        "Hard_VanillaPOTER_0.10": [REPO / f"results/matrix_c_hard/exact_matrix_c_300ep/poter_f0p1_s{s}/test_eval.json" for s in (1,2,3)],
        "Hard_TunedPOTER_0.30": [REPO / f"results/matrix_c_hard/exact_matrix_c_300ep/poter_f0p3_s{s}/test_eval.json" for s in (1,2,3)],
        "Hard_GroupDRO": [REPO / f"results/matrix_c_hard/exact_matrix_c_300ep/groupdro_s{s}/test_eval.json" for s in (1,2,3)],
        "Hard_AutoESS_0.43": [REPO / f"results/auto_ess_l1/matrix_c_hard/poter_auto_ess_t0p43_s{s}/test_eval.json" for s in (1,2,3)],
        "Hard_AutoESS_0.35": [REPO / f"results/auto_ess_l1/matrix_c_hard/poter_auto_ess_t0p35_s{s}/test_eval.json" for s in (1,2,3)],
        "Hard_FastDRO_only": [REPO / f"results/dual_chi2/matrix_c_hard/fastdro_only_r0p50_s{s}/test_eval.json" for s in (1,2,3)],
        "Hard_DualChi2_0.43_0.50": [REPO / f"results/dual_chi2/matrix_c_hard/dual_chi2_t0p43_r0p50_s{s}/test_eval.json" for s in (1,2,3)],
    }
    summary = {}
    for name, paths in groups.items():
        wgas, avgs, val_wgas, pgs, cms, recs, precs = [], [], [], [], [], [], []
        worst_grps = []
        for p in paths:
            d = json.loads(p.read_text(encoding="utf-8"))
            wgas.append(float(d["test_wga_percent"]))
            avgs.append(float(d["test_avg_percent"]))
            val_wgas.append(float(d["val_wga_percent"]))
            worst_grps.append(d["test_worst_group"])
            pg = [float(x) for x in d["per_group_test_acc_percent"]]
            pgs.append(pg)
            cm = np.array(d["confusion_matrix"], dtype=float)
            cms.append(cm)
            recs.append(np.diag(cm) / cm.sum(axis=1) * 100.0)
            precs.append(np.diag(cm) / cm.sum(axis=0) * 100.0)
        pg_mean = np.mean(pgs, axis=0)
        wga_of_mean = float(np.min(pg_mean))
        n_ge_815_mean = int(np.sum(pg_mean >= 81.5))
        n_ge_815_per_seed = [int(np.sum(np.array(pg) >= 81.5)) for pg in pgs]
        rec_mean = np.mean(recs, axis=0)
        prec_mean = np.mean(precs, axis=0)
        cm_mean = np.mean(cms, axis=0)
        print(f"{name:24s}: MeanOfWGA={np.mean(wgas):5.2f}±{np.std(wgas,ddof=1):4.2f} {[round(x,2) for x in wgas]} | WGAofMean={wga_of_mean:5.2f} (g{int(np.argmin(pg_mean))}) | >=81.5: mean={n_ge_815_mean}/32, seeds={n_ge_815_per_seed} | Avg={np.mean(avgs):.2f}±{np.std(avgs,ddof=1):.2f}")
        print(f"    Rec={[round(x,1) for x in rec_mean]} | Prec={[round(x,1) for x in prec_mean]} | Car->Moto={cm_mean[0,1]:.1f}, Bike->Moto={cm_mean[3,1]:.1f}")
        summary[name] = {
            "wgas": [round(x, 4) for x in wgas],
            "mean_of_wga": round(float(np.mean(wgas)), 2),
            "sd_of_wga": round(float(np.std(wgas, ddof=1)), 2),
            "wga_of_mean_group_acc": round(wga_of_mean, 2),
            "worst_group_of_mean": int(np.argmin(pg_mean)),
            "n_ge_815_on_mean_matrix": n_ge_815_mean,
            "n_ge_815_per_seed": n_ge_815_per_seed,
            "val_wga_mean": round(float(np.mean(val_wgas)), 2),
            "avg_mean": round(float(np.mean(avgs)), 2),
            "avg_sd": round(float(np.std(avgs, ddof=1)), 2),
            "rec_mean": [round(float(x), 2) for x in rec_mean],
            "prec_mean": [round(float(x), 2) for x in prec_mean],
            "car_to_moto_mean": round(float(cm_mean[0, 1]), 2),
            "bike_to_moto_mean": round(float(cm_mean[3, 1]), 2),
        }

    # Exact paired contrasts
    t_crit = 4.30265273
    def paired(a_key, b_key):
        diff = np.array(summary[a_key]["wgas"]) - np.array(summary[b_key]["wgas"])
        m = float(np.mean(diff))
        se = float(np.std(diff, ddof=1)) / math.sqrt(len(diff))
        return {"raw": [round(float(x), 2) for x in diff], "mean": round(m, 2), "ci95": [round(m - t_crit * se, 2), round(m + t_crit * se, 2)]}

    p_m2 = paired("Hard_DualChi2_0.43_0.50", "Hard_AutoESS_0.43")
    p_tun = paired("Hard_DualChi2_0.43_0.50", "Hard_TunedPOTER_0.30")
    inter_arr = (np.array(summary["Hard_DualChi2_0.43_0.50"]["wgas"])
                 - np.array(summary["Hard_AutoESS_0.43"]["wgas"])
                 - np.array(summary["Hard_FastDRO_only"]["wgas"])
                 + np.array(summary["Hard_ERM"]["wgas"]))
    im = float(np.mean(inter_arr))
    ise = float(np.std(inter_arr, ddof=1)) / math.sqrt(3)
    p_inter = {"raw": [round(float(x), 2) for x in inter_arr], "mean": round(im, 2), "ci95": [round(im - t_crit * ise, 2), round(im + t_crit * ise, 2)]}
    print("\nPaired Contrasts (n=3, df=2, t=4.303):")
    print("  Dual - AutoESS(0.43):  ", p_m2)
    print("  Dual - TunedPOTER(0.3):", p_tun)
    print("  2x2 Interaction:       ", p_inter)
    summary["_paired_contrasts"] = {"dual_minus_autoess043": p_m2, "dual_minus_tuned030": p_tun, "interaction_2x2": p_inter}

    # Audit Waterbirds JSONs too
    print("\n--- Waterbirds Logs Audit ---")
    wb_dirs = {
        "WB_AutoESS_0.43": sorted((REPO / "results/dual_chi2/waterbirds_tau043").glob("auto_ess*/*test_eval*.json")),
        "WB_DualChi2_0.43_0.50": sorted((REPO / "results/dual_chi2/waterbirds_tau043").glob("dual_chi2*/*test_eval*.json")),
        "WB_DualChi2_0.12_0.50": sorted((REPO / "results/dual_chi2/waterbirds_tau012").glob("dual_chi2_t0p12*/*test_eval*.json")),
        "WB_DualChi2_0.18_0.50": sorted((REPO / "results/dual_chi2/waterbirds_tau012").glob("dual_chi2_t0p18*/*test_eval*.json")),
    }
    for name, paths in wb_dirs.items():
        if not paths:
            continue
        wgas, adjs, avgs = [], [], []
        for p in paths:
            d = json.loads(p.read_text(encoding="utf-8"))
            wgas.append(float(d["test_wga_percent"]))
            adjs.append(float(d["test_adj_avg_percent"]))
            avgs.append(float(d["test_avg_percent"]))
        sd_w = float(np.std(wgas, ddof=1)) if len(wgas) > 1 else 0.0
        sd_a = float(np.std(adjs, ddof=1)) if len(adjs) > 1 else 0.0
        print(f"  {name:24s} (n={len(paths)}): WGA={np.mean(wgas):.2f}±{sd_w:.2f} {[round(x,2) for x in wgas]} | AdjAvg={np.mean(adjs):.2f}±{sd_a:.2f} | UnadjAvg={np.mean(avgs):.2f}")
    return summary


class ImgDS(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.inference_mode()
def extract_frozen_r50(paths, device):
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    backbone = torch.nn.Sequential(*list(model.children())[:-1]).to(device).eval()
    loader = DataLoader(ImgDS(paths), batch_size=128, shuffle=False, num_workers=0)
    out = []
    for x in loader:
        out.append(backbone(x.to(device)).flatten(1).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def compute_true_group_table(name, f_star, tr_y, tr_g, K, M, configs):
    N = len(tr_y)
    B = 128
    print(f"\n--- True Offline Group Stats: {name} (N={N}, K={K}, M={M}) ---")
    rows_out = {}
    for cfg_name, kind, param in configs:
        if kind == "uniform":
            w = np.ones(N, dtype=np.float64)
        elif kind == "vanilla":
            w = ot_reweight.compute_sample_weights(f_star, tr_y, f_power=param, clip_cap=20.0)
        else:
            w, _ = ot_reweight.compute_auto_ess_weights(f_star, tr_y, target_ess_ratio=param, clip_cap=20.0)
        w = np.asarray(w, dtype=np.float64)
        P = w / w.sum()
        glob_ess = 1.0 / float(np.sum(P ** 2))
        cls_ess = []
        grp_stats = []
        for y in range(K):
            my = (tr_y == y)
            wy = w[my]
            ay = wy / wy.sum()
            ess_y = 1.0 / float(np.sum(ay ** 2))
            cls_ess.append(ess_y)
            pi_y = float(P[my].sum())
            decomp_rhs = 0.0
            for b in range(M):
                gid = y * M + b
                mg = (tr_g == gid)
                n_g = int(mg.sum())
                if n_g == 0:
                    continue
                ag = w[mg] / wy.sum()
                q_g = float(ag.sum())
                ess_g = float((q_g ** 2) / np.sum(ag ** 2)) if q_g > 0 else 0.0
                if q_g > 0:
                    decomp_rhs += (q_g ** 2) / ess_g
                glob_g = pi_y * q_g
                Pg = P[mg]
                exp_dist = float(np.sum(1.0 - (1.0 - Pg) ** N))
                grp_stats.append({
                    "g": gid, "n_g": n_g, "q_g": round(q_g, 5), "glob_g": round(glob_g, 5),
                    "ess_g": round(ess_g, 2), "exp_batch": round(B * glob_g, 2),
                    "p_zero_batch": round((1.0 - glob_g) ** B, 4),
                    "exp_distinct_epoch": round(exp_dist, 2),
                })
            assert abs((1.0 / ess_y) - decomp_rhs) < 1e-10
        min_ess_r = min(grp_stats, key=lambda r: r["ess_g"])
        min_mass_r = min(grp_stats, key=lambda r: r["glob_g"])
        max_p0_r = max(grp_stats, key=lambda r: r["p_zero_batch"])
        min_dist_r = min(grp_stats, key=lambda r: r["exp_distinct_epoch"])
        min_proxy = min(cls_ess) / M
        print(f"  {cfg_name:18s} | GlobESS={100*glob_ess/N:5.2f}% | MinProxy={min_proxy:5.1f} | "
              f"MinTrueESS_g={min_ess_r['ess_g']:5.2f}/{min_ess_r['n_g']} (g{min_ess_r['g']}) | "
              f"MinMass={100*min_mass_r['glob_g']:.3f}% (g{min_mass_r['g']}, E[B]={min_mass_r['exp_batch']:.2f}, P0={100*max_p0_r['p_zero_batch']:.1f}%) | "
              f"MinE[dist]={min_dist_r['exp_distinct_epoch']:.2f}/{min_dist_r['n_g']} (g{min_dist_r['g']})")
        rows_out[cfg_name] = {
            "global_ess_pct": round(100 * glob_ess / N, 2),
            "cls_ess": [round(x, 2) for x in cls_ess],
            "min_proxy_ess_y_over_M": round(min_proxy, 2),
            "min_true_ess_g": min_ess_r,
            "min_glob_mass_g": min_mass_r,
            "max_p_zero_batch_g": max_p0_r,
            "min_exp_distinct_g": min_dist_r,
        }
    return rows_out


def audit_p11(df_mod: pd.DataFrame, df_hard: pd.DataFrame):
    print("\n" + "=" * 72)
    print("P1.1: TRUE OFFLINE GROUP STATISTICS (FROZEN RESNET-50 FP32)")
    print("=" * 72)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rv_dir = REPO / "data" / "roadvehicles" / "data" / "final_dataset"

    # Extract RV Moderate Train (7200) + Conflicting Val Reference (840)
    tr_mod = df_mod[df_mod["split"] == 0].reset_index(drop=True)
    va_mod = df_mod[df_mod["split"] == 1].reset_index(drop=True)
    va_g = (va_mod["y"].to_numpy() * 8 + va_mod["place"].to_numpy())
    ref_mask = np.array([ROLES_FLAT[g] == "C" for g in va_g])
    ref_df = va_mod[ref_mask].reset_index(drop=True)

    t0 = time.time()
    X_tr_mod = extract_frozen_r50([rv_dir / fn for fn in tr_mod["img_filename"]], device)
    X_ref_rv = extract_frozen_r50([rv_dir / fn for fn in ref_df["img_filename"]], device)
    print(f"Extracted RV Moderate Train ({len(tr_mod)}) + Ref ({len(ref_df)}) in {time.time()-t0:.1f}s")

    y_tr_mod = tr_mod["y"].to_numpy()
    g_tr_mod = y_tr_mod * 8 + tr_mod["place"].to_numpy()
    y_ref_rv = ref_df["y"].to_numpy()
    f_mod = ot_reweight.compute_ot_potentials(X_tr_mod, y_tr_mod, X_ref_rv, y_ref_rv, reg_scale=0.03, device=str(device))
    out_mod = compute_true_group_table("RoadVehicles Moderate", f_mod, y_tr_mod, g_tr_mod, 4, 8, [
        ("Uniform ERM", "uniform", None),
        ("Vanilla a=0.10", "vanilla", 0.10),
        ("Vanilla a=0.30", "vanilla", 0.30),
        ("Auto-ESS t=0.43", "auto_ess", 0.43),
    ])

    # Slice Hard Train (4000) directly from Moderate features by img_id!
    id_to_idx = {int(iid): idx for idx, iid in enumerate(tr_mod["img_id"].to_numpy())}
    tr_hard = df_hard[df_hard["split"] == 0].reset_index(drop=True)
    h_idx = np.array([id_to_idx[int(iid)] for iid in tr_hard["img_id"].to_numpy()])
    X_tr_hard = X_tr_mod[h_idx]
    y_tr_hard = tr_hard["y"].to_numpy()
    g_tr_hard = y_tr_hard * 8 + tr_hard["place"].to_numpy()
    f_hard = ot_reweight.compute_ot_potentials(X_tr_hard, y_tr_hard, X_ref_rv, y_ref_rv, reg_scale=0.03, device=str(device))
    out_hard = compute_true_group_table("RoadVehicles Hard", f_hard, y_tr_hard, g_tr_hard, 4, 8, [
        ("Uniform ERM", "uniform", None),
        ("Vanilla a=0.10", "vanilla", 0.10),
        ("Vanilla a=0.30", "vanilla", 0.30),
        ("Auto-ESS t=0.35", "auto_ess", 0.35),
        ("Auto-ESS t=0.43", "auto_ess", 0.43),
    ])

    # Waterbirds
    wb_dir = REPO / "data" / "waterbirds"
    wb_meta = pd.read_csv(wb_dir / "metadata.csv")
    wb_img_root = wb_dir / "waterbird_complete95_forest2water2"
    if not wb_img_root.exists():
        # Check where waterbirds images live
        cands = [wb_dir, wb_dir / "cub" / "CUB_200_2011" / "images"]
        for c in cands:
            if (c / wb_meta["img_filename"].iloc[0]).exists():
                wb_img_root = c
                break
    out_wb = {}
    if (wb_img_root / wb_meta["img_filename"].iloc[0]).exists():
        t1 = time.time()
        wb_tr = wb_meta[wb_meta["split"] == 0].reset_index(drop=True)
        wb_va = wb_meta[wb_meta["split"] == 1].reset_index(drop=True)
        wb_va_g = wb_va["y"].to_numpy() * 2 + wb_va["place"].to_numpy()
        wb_ref = wb_va[(wb_va_g == 1) | (wb_va_g == 2)].reset_index(drop=True)
        X_wb_tr = extract_frozen_r50([wb_img_root / fn for fn in wb_tr["img_filename"]], device)
        X_wb_ref = extract_frozen_r50([wb_img_root / fn for fn in wb_ref["img_filename"]], device)
        print(f"Extracted Waterbirds Train ({len(wb_tr)}) + Ref ({len(wb_ref)}) in {time.time()-t1:.1f}s")
        y_wb_tr = wb_tr["y"].to_numpy()
        g_wb_tr = y_wb_tr * 2 + wb_tr["place"].to_numpy()
        f_wb = ot_reweight.compute_ot_potentials(X_wb_tr, y_wb_tr, X_wb_ref, wb_ref["y"].to_numpy(), reg_scale=0.03, device=str(device))
        out_wb = compute_true_group_table("Waterbirds", f_wb, y_wb_tr, g_wb_tr, 2, 2, [
            ("Uniform ERM", "uniform", None),
            ("Vanilla a=0.10", "vanilla", 0.10),
            ("Auto-ESS t=0.12", "auto_ess", 0.12),
            ("Auto-ESS t=0.18", "auto_ess", 0.18),
            ("Auto-ESS t=0.43", "auto_ess", 0.43),
        ])
    else:
        print("  [NOTE] Waterbirds raw composite images not unpacked locally; skipping WB feature re-extraction.")

    return {"rv_moderate": out_mod, "rv_hard": out_hard, "waterbirds": out_wb}


if __name__ == "__main__":
    r_p01, df_mod, df_hard = audit_p01()
    r_p02 = audit_p02_and_p16()
    out = OUT_DIR / "phase0_audit_summary.json"
    out.write_text(json.dumps({"p01": r_p01, "p02": r_p02}, indent=2), encoding="utf-8")
    print(f"\nALL PHASE 0 AUDITS COMPLETE -> {out}")
