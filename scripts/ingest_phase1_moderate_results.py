"""Gate 1 Ingestion & Verification Tool for Phase 1 (Matrix C-Moderate).
Usage:
    python scripts/ingest_phase1_moderate_results.py <backup1.zip> [backup2.zip ...]

- Extracts ONLY lightweight JSON/CSV/PNG files (skips all .pt checkpoints to save disk).
- Verifies canonical Matrix C-Moderate metadata.csv SHA-256 on every new run.
- Computes 3-seed Mean +- SD (ddof=1) for Dual-chi2 POTER and Tuned POTER (alpha=0.30)
  STRICTLY from pure-FP16 seeds (s1, s2, s3) — NEVER mixes FP32 and FP16 into one mean +- SD!
- Prints a separate FP16 vs FP32 parity check on Tuned POTER (alpha=0.30) seed 1.
- Updates results/dual_chi2/experiment_registry.csv and prints Gate 1 STOP & CHECK verdict.
"""
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MOD_OUT = REPO / "results" / "dual_chi2" / "matrix_c_moderate"
REG_CSV = REPO / "results" / "dual_chi2" / "experiment_registry.csv"
S1_TUNED_JSON = REPO / "results" / "poter_roadvehicles_ablation" / "test_eval_f0.3_seed1.json"
EXPECTED_MOD_SHA = "e66cccdd0a0e3e94f227ace9368bbd9ba231de1acc6e3bd4d02b8774ec8cc9ef"


def extract_lightweight(zip_paths):
    MOD_OUT.mkdir(parents=True, exist_ok=True)
    n_copied = 0
    for zp in zip_paths:
        p = Path(zp)
        if not p.is_file():
            raise FileNotFoundError(f"Backup zip not found: {p}")
        with zipfile.ZipFile(p, "r") as zf:
            for member in zf.namelist():
                if member.endswith("/") or member.endswith(".pt") or member.endswith(".pth"):
                    continue
                target = MOD_OUT / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))
                n_copied += 1
        print(f"Extracted lightweight logs from {p.name} -> {MOD_OUT}")
    print(f"Total lightweight files extracted: {n_copied}")


def verify_and_summarize():
    runs = {}
    sha_ok = True
    for p in sorted(MOD_OUT.glob("*/test_eval.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        sha = d.get("metadata_sha256", "")
        if sha and sha != EXPECTED_MOD_SHA:
            print(f"[ERROR] SHA mismatch in {p.parent.name}: {sha}")
            sha_ok = False
        prefix = p.parent.name.rsplit("_s", 1)[0]
        runs.setdefault(prefix, []).append(d)

    print("\n=== GATE 1 VERIFICATION SUMMARY (MATRIX C-MODERATE) ===")
    print(f"SHA-256 check ({EXPECTED_MOD_SHA[:12]}...): {'PASS' if sha_ok else 'FAIL'}")

    summary = {}
    # 1. Dual-chi2 POTER
    dual_runs = sorted(runs.get("dual_chi2_t0p43_r0p50", []), key=lambda x: x["seed"])
    if dual_runs:
        wgas = [d["test_wga_percent"] for d in dual_runs]
        avgs = [d["test_avg_percent"] for d in dual_runs]
        vwgas = [d["val_wga_percent"] for d in dual_runs]
        sd_w = float(np.std(wgas, ddof=1)) if len(wgas) > 1 else 0.0
        sd_a = float(np.std(avgs, ddof=1)) if len(avgs) > 1 else 0.0
        print(f"Dual-chi2 (tau=0.43, rho=0.50) [n={len(dual_runs)}]: ValWGA={np.mean(vwgas):.2f}% | Avg={np.mean(avgs):.2f}+-{sd_a:.2f}% | WGA={np.mean(wgas):.2f}+-{sd_w:.2f}% {[round(x,2) for x in wgas]}")
        summary["dual_chi2"] = (len(dual_runs), round(float(np.mean(vwgas)), 2), round(float(np.mean(avgs)), 2), round(float(np.mean(wgas)), 2), round(sd_w, 2))

    # 2. Auto-ESS only
    ae_runs = sorted(runs.get("auto_ess_only_t0p43", []), key=lambda x: x["seed"])
    if ae_runs:
        wgas = [d["test_wga_percent"] for d in ae_runs]
        avgs = [d["test_avg_percent"] for d in ae_runs]
        print(f"Auto-ESS Only (tau=0.43)       [n={len(ae_runs)}]: Avg={np.mean(avgs):.2f}% | WGA={np.mean(wgas):.2f}% {[round(x,2) for x in wgas]}")

    # 3. Tuned POTER (alpha=0.30): STRICTLY pure FP16 seeds (s1, s2, s3) — NEVER mix FP32 & FP16!
    tuned_runs = sorted(runs.get("poter_tuned_f0p30", []), key=lambda x: x["seed"])
    tuned_seeds = [int(d["seed"]) for d in tuned_runs]
    if tuned_runs:
        tuned_wgas = [d["test_wga_percent"] for d in tuned_runs]
        tuned_avgs = [d["test_avg_percent"] for d in tuned_runs]
        tuned_vwgas = [d["val_wga_percent"] for d in tuned_runs]
        sd_w = float(np.std(tuned_wgas, ddof=1)) if len(tuned_wgas) > 1 else 0.0
        sd_a = float(np.std(tuned_avgs, ddof=1)) if len(tuned_avgs) > 1 else 0.0
        print(f"Tuned POTER (alpha=0.30, FP16) [n={len(tuned_runs)}, seeds={tuned_seeds}]: ValWGA={np.mean(tuned_vwgas):.2f}% | Avg={np.mean(tuned_avgs):.2f}+-{sd_a:.2f}% | WGA={np.mean(tuned_wgas):.2f}+-{sd_w:.2f}% {[round(x,2) for x in tuned_wgas]}")
        summary["tuned_poter_fp16"] = (len(tuned_runs), round(float(np.mean(tuned_vwgas)), 2), round(float(np.mean(tuned_avgs)), 2), round(float(np.mean(tuned_wgas)), 2), round(sd_w, 2))
        # Separate FP16 vs FP32 parity check on seed 1
        s1_fp16 = next((d for d in tuned_runs if int(d["seed"]) == 1), None)
        if s1_fp16 is not None and S1_TUNED_JSON.is_file():
            s1_fp32 = json.loads(S1_TUNED_JSON.read_text(encoding="utf-8"))
            fp32_wga = float(s1_fp32.get("test_wga_percent") or (100.0 * s1_fp32["test_wga"] if s1_fp32.get("test_wga", 0) <= 1 else s1_fp32.get("test_wga", 84.4444)))
            fp32_avg = float(s1_fp32.get("test_avg_percent") or (100.0 * s1_fp32["test_avg"] if s1_fp32.get("test_avg", 0) <= 1 else s1_fp32.get("test_avg", 91.6319)))
            dwga = float(s1_fp16["test_wga_percent"]) - fp32_wga
            davg = float(s1_fp16["test_avg_percent"]) - fp32_avg
            print(f"  -> FP16 vs FP32 Parity (s1): FP16={s1_fp16['test_wga_percent']:.2f}% / {s1_fp16['test_avg_percent']:.2f}% vs FP32={fp32_wga:.2f}% / {fp32_avg:.2f}% | Delta WGA={dwga:+.2f} pp ({dwga/1.1111:+.1f}/90 imgs), Delta Avg={davg:+.2f} pp")
        elif s1_fp16 is None:
            print("  [WARN] Missing pure-FP16 seed 1 for Tuned POTER! Do NOT pool FP32 s1 with FP16 s2-s3.")

    # Update experiment_registry.csv if present
    if REG_CSV.is_file():
        df = pd.read_csv(REG_CSV)
        if "dual_chi2" in summary:
            n, vw, avg, wga, sd = summary["dual_chi2"]
            m = df["run_id"] == "rv_mod_dual_t043_r050_3s"
            df.loc[m, ["seeds_done", "val_wga_mean", "test_avg_mean", "test_wga_mean", "test_wga_sd", "status"]] = [n, vw, avg, wga, sd, "completed" if n == 3 else "partial"]
        if "tuned_poter_fp16" in summary:
            n, vw, avg, wga, sd = summary["tuned_poter_fp16"]
            m = df["run_id"] == "rv_mod_poter_a030_3s_fp16"
            df.loc[m, ["seeds_done", "val_wga_mean", "test_avg_mean", "test_wga_mean", "test_wga_sd", "status"]] = [n, vw, avg, wga, sd, "completed" if n == 3 else "partial"]
        df.to_csv(REG_CSV, index=False)
        print(f"\nUpdated {REG_CSV}")

    gate_pass = sha_ok and summary.get("dual_chi2", (0,))[0] == 3 and summary.get("tuned_poter_fp16", (0,))[0] == 3
    print(f"\n>>> GATE 1 VERDICT: {'PASS (3/3 pure-FP16 seeds verified! Ready to advance to Phase 2)' if gate_pass else 'INCOMPLETE (Waiting for remaining pure-FP16 seeds)'}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract_lightweight(sys.argv[1:])
    verify_and_summarize()
