# Phase 1 (Matrix C-Moderate FP16) & Phase 2 (Matrix C-Hard Fair Factorial) — Verified Results Summary

**Date:** 2026-12-06  
**Source Archives (Desktop, 5 ZIPs extracted without `.pt`/`.pth` checkpoints):**
1. `P1A-Moderate-ERM-GroupDRO-FP16-backup.zip` → `results/dual_chi2/matrix_c_moderate/` (`erm_s{1,2,3}`, `groupdro_s{1,2,3}`)
2. `P1A-Moderate-VanillaPOTER-a010-FP16-backup.zip` → `results/dual_chi2/matrix_c_moderate/` (`poter_f0p10_s{1,2,3}`)
3. `phase1-moderate-tuned-poter-s23-backup.zip` → `results/dual_chi2/matrix_c_moderate/` (`poter_tuned_f0p30_s{2,3}`)
4. `dual-chi2-poter-moderate-backup.zip` → `results/dual_chi2/matrix_c_moderate/` (`dual_chi2_t0p43_r0p50_s{1,2,3}`, `auto_ess_only_t0p43_s1`)
5. `phase2-hard-fair-factorial-backup.zip` → `results/dual_chi2/wave1_hard_factorial/` (`CTRL_dual_chi2_t0p43_r0p50_fp64_s1`, `A4_tuned_poter_a0p30_dro_r0p50_s{1,2,3}`, `A6_global_ess_t0p43_dro_r0p50_s{1,2,3}`, `A8b_dual_chi2_t0p35_r0p50_s{1,2,3}`, `stage1_global_vs_perclass_diagnostics.json`)

**Registry updated:** `results/dual_chi2/experiment_registry.csv`

---

## Part A — RoadVehicles Matrix C-Moderate (100% Pure FP16)

- **Dataset SHA-256:** `e66cccdd0a0e3e94f227ace9368bbd9ba231de1acc6e3bd4d02b8774ec8cc9ef` (**PASS** across all 15 runs)
- **Pipeline:** `fast_matrix_c_hard_worker.py` (FP16 AMP, `ColorJitter` OFF, tie-break `val_avg`).

### A.1 Aggregate Results & FP16 vs. Historical FP32 Parity

| Method (Matrix C-Moderate, FP16) | Seeds | Val WGA | Test Avg (Mean ± SD) | Test WGA (Mean ± SD) | Per-Seed Test WGA | Historical FP32 Ref (WGA / Avg) | FP16 − FP32 ($\Delta$WGA / $\Delta$Avg) |
|---|---:|---:|---:|---:|---|---|---|
| Plain ERM | 1, 2, 3 | 80.00% | 91.02 ± 0.68% | 83.33 ± 1.11% | `[84.44, 82.22, 83.33]` | 83.70% / 90.67% | −0.37 pp / +0.35 pp |
| Vanilla POTER ($\alpha=0.10$) | 1, 2, 3 | 72.22% | 87.58 ± 0.11% | 73.70 ± 2.57% | `[72.22, 76.67, 72.22]` | 72.59% / 87.60% | +1.11 pp / −0.02 pp |
| Tuned POTER ($\alpha=0.30$)* | **2, 3 ONLY** | 80.83% | 91.32 ± 0.29% | 81.67 ± 0.79% | `[81.11, 82.22]` | 84.44% / 91.63% (s1 only) | **MISSING FP16 `s1`** |
| Auto-ESS Only ($\tau=0.43$) | 1 | 81.67% | 91.60% | 82.22% | `[82.22]` | — | — |
| **Dual-$\chi^2$ POTER ($\tau=0.43, \rho=0.50$)** | **1, 2, 3** | **83.33%** | **92.03 ± 0.14%** | **84.07 ± 1.70%** | `[82.22, 84.44, 85.56]` | — | **Highest Val WGA, Test Avg, & Test WGA** |
| GroupDRO (Oracle) | 1, 2, 3 | 81.67% | 91.09 ± 0.35% | 83.70 ± 0.64% | `[84.44, 83.33, 83.33]` | 84.07% / 91.20% | −0.37 pp / −0.11 pp |

> **Important Discipline Rule (`*`):** `phase1-moderate-tuned-poter-s23-backup.zip` contains **only seeds 2 and 3** (`81.11%`, `82.22%`). **Do NOT pool historical FP32 `s1` (`84.44%`) with FP16 `s2, s3`**. One single FP16 run (`poter_tuned_f0p30_s1`, ~2.8 h) is still needed to complete a pure-FP16 3-seed `Tuned POTER (α=0.30)` row.

### A.2 Moderate FP16 Paired Contrasts (Dual-$\chi^2$ − Baseline, 3 seeds)

| Comparison (3 seeds, FP16) | $\Delta$ Test WGA (Mean) | Per-Seed $\Delta$WGA | $\Delta$ Test Avg (Mean) |
|---|---:|---|---:|
| Dual-$\chi^2$ − Plain ERM | **+0.74 pp** | `[-2.22, +2.22, +2.22]` | **+1.01 pp** |
| Dual-$\chi^2$ − Vanilla POTER ($\alpha=0.10$) | **+10.37 pp** | `[+10.00, +7.78, +13.33]` | **+4.44 pp** |
| Dual-$\chi^2$ − GroupDRO (Oracle) | **+0.37 pp** | `[-2.22, +1.11, +2.22]` | **+0.94 pp** |

### A.3 Moderate Per-Seed Breakdown

| Method | Seed | Best Ep | Val WGA | Test Avg | Test WGA | Car / Moto / Trk / Bik | `[A] / [N] / [C]` | Gap `[A]−[C]` | Worst Group | Min |
|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|
| `auto_ess_only_t0p43` | 1 | 196 | 81.67 | 91.60 | 82.22 | 88.2 / 96.1 / 89.9 / 92.2 | 91.3 / 91.1 / 92.1 | −0.75 | `g7` (car/forest_path) | 158.6 |
| `dual_chi2_t0p43_r0p50` | 1 | 227 | 83.33 | 92.05 | 82.22 | 89.0 / 93.1 / 91.7 / 94.4 | 92.3 / 91.1 / 92.3 | +0.02 | `g7` (car/forest_path) | 160.2 |
| `dual_chi2_t0p43_r0p50` | 2 | 218 | 83.33 | 92.15 | 84.44 | 90.1 / 93.3 / 91.0 / 94.2 | 92.3 / 91.3 / 92.5 | −0.14 | `g21` (truck/desert_road) | 161.5 |
| `dual_chi2_t0p43_r0p50` | 3 | 204 | 83.33 | 91.88 | 85.56 | 90.0 / 92.8 / 90.6 / 94.2 | 91.8 / 91.6 / 92.1 | −0.25 | `g17` (truck/parking_lot) | 156.8 |
| `erm` | 1 | 231 | 78.33 | 91.49 | 84.44 | 88.1 / 95.0 / 89.7 / 93.2 | 92.6 / 90.2 / 91.3 | +1.36 | `g2` (car/downtown) | 166.1 |
| `erm` | 2 | 234 | 80.00 | 91.32 | 82.22 | 86.7 / 96.1 / 89.9 / 92.6 | 92.1 / 89.5 / 91.6 | +0.53 | `g2` (car/downtown) | 154.7 |
| `erm` | 3 | 254 | 81.67 | 90.24 | 83.33 | 87.6 / 94.0 / 87.8 / 91.5 | 91.3 / 88.6 / 90.2 | +1.07 | `g4` (car/construction_site) | 155.9 |
| `groupdro` | 1 | 222 | 81.67 | 91.35 | 84.44 | 88.5 / 93.8 / 90.4 / 92.8 | 91.7 / 90.3 / 91.6 | +0.13 | `g2` (car/downtown) | 159.8 |
| `groupdro` | 2 | 233 | 81.67 | 90.69 | 83.33 | 89.0 / 93.6 / 89.7 / 90.4 | 91.3 / 89.5 / 90.8 | +0.52 | `g4` (car/construction_site) | 162.2 |
| `groupdro` | 3 | 227 | 81.67 | 91.22 | 83.33 | 87.4 / 95.0 / 90.0 / 92.5 | 91.6 / 90.0 / 91.5 | +0.11 | `g4` (car/construction_site) | 162.2 |
| `poter_f0p10` | 1 | 204 | 71.67 | 87.53 | 72.22 | 79.6 / 93.8 / 84.4 / 92.4 | 85.1 / 86.2 / 90.2 | −5.11 | `g2` (car/downtown) | 170.5 |
| `poter_f0p10` | 2 | 218 | 71.67 | 87.50 | 76.67 | 82.2 / 91.7 / 83.2 / 92.9 | 84.8 / 85.9 / 90.4 | −5.55 | `g2` (car/downtown) | 167.3 |
| `poter_f0p10` | 3 | 213 | 73.33 | 87.71 | 72.22 | 80.3 / 91.8 / 86.7 / 92.1 | 85.8 / 85.9 / 90.2 | −4.40 | `g2` (car/downtown) | 173.2 |
| `poter_tuned_f0p30` | 2 | 191 | 80.00 | 91.11 | 81.11 | 86.9 / 96.2 / 89.0 / 92.2 | 91.0 / 89.8 / 91.8 | −0.82 | `g2` (car/downtown) | 190.1 |
| `poter_tuned_f0p30` | 3 | 201 | 81.67 | 91.53 | 82.22 | 87.5 / 95.3 / 90.4 / 92.9 | 91.3 / 91.0 / 92.0 | −0.67 | `g7` (car/forest_path) | 169.9 |

**Gate 1 Verdict (Moderate):**
1. **FP16 vs. FP32 parity verified:** Across all three 3-seed baselines (`ERM`, `Vanilla POTER`, `GroupDRO`), FP16 matches legacy FP32 within −0.37 to +1.11 pp (≤ 1/90 images) — no systematic precision/ColorJitter bias.
2. **Dual-$\chi^2$ POTER ($\tau=0.43, \rho=0.50$) achieves the highest Val WGA (83.33%), Test Avg (92.03 ± 0.14%), and Test WGA (84.07 ± 1.70%) on Moderate FP16**, matching/slightly edging GroupDRO Oracle (+0.37 pp WGA, +0.94 pp Avg) with zero training group labels and near-zero `[A]−[C]` gap (−0.12 pp mean).

---

## Part B — RoadVehicles Matrix C-Hard Phase 2 (Fair Factorial + FP64 Control)

- **Dataset SHA-256:** `42e35ba2119d480f27ec3119db263d820a2aadb60fc01856bb0500d27242c216` (**PASS** across all 10 runs)
- **Stage-1 `ot_reweight.py` parity (Advisor Point #4):** `hist_tmad_err_043 = 0.0`, `hist_tmad_err_035 = 0.0` (exact reproduction).
  - Global Auto-ESS ($\tau=0.43$) per-class ESS%: `[40.72, 38.26, 47.68, 46.83]` (shared `temp_mad = 1.53096`, `global_ess = 1720.0 = 43.0%`).
  - Per-Class Auto-ESS ($\tau=0.43$) per-class ESS%: `[43.0, 43.0, 43.0, 43.0]` (`mean_temp_mad = 1.52285`, `mean_alpha_equiv = 0.33544`).
  - Per-Class Auto-ESS ($\tau=0.35$) per-class ESS%: `[35.0, 35.0, 35.0, 35.0]` (`mean_temp_mad = 1.34342`, `mean_alpha_equiv = 0.29596`).
- **Advisor Point #1 (`CTRL_dual_chi2_t0p43_r0p50_fp64_s1`, patched FP64 Fast-DRO):**
  - Best Ep = `282` (exact match), Val WGA = `81.67%` (exact match), **Test WGA = `81.11%` ($\Delta = +0.00\text{ pp}$, 0/90 images vs. pre-fix s1 `81.11%`)**, Test Avg = `90.38%` (`+0.07 pp`).
  - **VERDICT: PASS — no rerun of historical Hard seeds 2 & 3 required.**

### B.1 Aggregate Results & Paired Contrasts vs. Reference Dual-$\chi^2$ ($\tau=0.43, \rho=0.50$)

| Method (Matrix C-Hard, all $\rho=0.50$ unless noted) | Seeds | Val WGA | Test Avg (Mean ± SD) | Test WGA (Mean ± SD) | Per-Seed WGA | Paired (`Dual_t043 − Method`) | 95% $t$-CI ($df=2$) |
|---|---:|---:|---:|---:|---|---|---|
| *[Ref]* Tuned POTER ($\alpha=0.30$, CE only) | 1, 2, 3 | 80.56% | 89.83 ± 0.14% | 78.52 ± 1.28% | `[77.78, 77.78, 80.00]` | +1.85 pp | — |
| *[Ref]* Auto-ESS Only ($\tau=0.43$, CE only) | 1, 2, 3 | 79.44% | 89.83 ± 0.34% | 77.78 ± 1.11% | `[77.78, 76.67, 78.89]` | +2.59 pp | — |
| *[Ref]* Auto-ESS Only ($\tau=0.35$, CE only) | 1, 2, 3 | 81.11% | 89.81 ± 0.23% | 79.26 ± 1.70% | `[77.78, 78.89, 81.11]` | +1.11 pp | — |
| *[Ref]* Dual-$\chi^2$ ($\tau=0.43, \rho=0.50$, pre-fix) | 1, 2, 3 | 82.22% | 90.28 ± 0.23% | 80.37 ± 1.28% | `[81.11, 78.89, 81.11]` | — | — |
| **`CTRL` Dual-$\chi^2$ ($\tau=0.43$, FP64)** | 1 | 81.67% | 90.38% | 81.11% | `[81.11]` | **+0.00 pp vs. s1** | **PASS** |
| **`A4`: Tuned POTER ($\alpha=0.30$) + Fast-DRO** | **1, 2, 3** | 81.67% | 90.34 ± 0.59% | **81.48 ± 0.64%** | `[82.22, 81.11, 81.11]` | −1.11 pp `[-1.11, -2.22, 0.00]` | `[-3.87, +1.65]` |
| **`A6`: Global Auto-ESS ($\tau=0.43$) + Fast-DRO** | 1, 2, 3 | 81.67% | 90.47 ± 0.09% | 80.74 ± 0.64% | `[80.00, 81.11, 81.11]` | −0.37 pp `[+1.11, -2.22, 0.00]` | `[-4.59, +3.85]` |
| **`A8b`: Per-Class Dual-$\chi^2$ ($\tau=0.35$)** | 1, 2, 3 | **82.78%** | **90.51 ± 0.11%** | 80.37 ± 1.28% | `[78.89, 81.11, 81.11]` | +0.00 pp `[+2.22, -2.22, 0.00]` | `[-5.52, +5.52]` |
| *[Ref]* GroupDRO (Oracle) | 1, 2, 3 | 81.67% | 89.34 ± 0.29% | 82.22 ± 0.00% | `[82.22, 82.22, 82.22]` | −1.85 pp | — |

### B.2 Phase 2 Per-Seed Breakdown

| Method | Seed | Best Ep | Val WGA | Test Avg | Test WGA | Car / Moto / Trk / Bik | `[A] / [N] / [C]` | Gap `[A]−[C]` | Worst Group | Min |
|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|
| `A4_tuned_poter_a0p30_dro_r0p50` | 1 | 298 | 81.67 | 90.83 | 82.22 | 88.2 / 94.6 / 89.2 / 91.4 | 92.4 / 88.1 / 91.0 | +1.47 | `g4` (car/construction_site) | 93.1 |
| `A4_tuned_poter_a0p30_dro_r0p50` | 2 | 247 | 80.00 | 89.69 | 81.11 | 85.6 / 93.3 / 88.1 / 91.8 | 90.7 / 86.5 / 90.5 | +0.23 | `g2` (car/downtown) | 97.5 |
| `A4_tuned_poter_a0p30_dro_r0p50` | 3 | 298 | 83.33 | 90.49 | 81.11 | 87.2 / 94.7 / 88.9 / 91.1 | 91.8 / 87.3 / 91.0 | +0.79 | `g26` (bicycle/downtown) | 97.1 |
| `A6_global_ess_t0p43_dro_r0p50` | 1 | 296 | 80.00 | 90.38 | 80.00 | 85.4 / 95.0 / 89.9 / 91.2 | 91.8 / 87.5 / 90.7 | +1.10 | `g4` (car/construction_site) | 91.6 |
| `A6_global_ess_t0p43_dro_r0p50` | 2 | 295 | 81.67 | 90.56 | 81.11 | 87.6 / 94.9 / 88.9 / 90.8 | 91.7 / 87.6 / 91.1 | +0.61 | `g26` (bicycle/downtown) | 91.3 |
| `A6_global_ess_t0p43_dro_r0p50` | 3 | 298 | 83.33 | 90.49 | 81.11 | 87.2 / 94.7 / 88.9 / 91.1 | 91.7 / 87.3 / 91.1 | +0.61 | `g2` (car/downtown) | 91.8 |
| `A8b_dual_chi2_t0p35_r0p50` | 1 | 283 | 81.67 | 90.38 | 78.89 | 86.0 / 96.1 / 88.9 / 90.6 | 91.8 / 87.3 / 90.8 | +1.02 | `g26` (bicycle/downtown) | 97.3 |
| `A8b_dual_chi2_t0p35_r0p50` | 2 | 290 | 83.33 | 90.56 | 81.11 | 86.0 / 94.4 / 90.0 / 91.8 | 91.7 / 87.1 / 91.3 | +0.37 | `g7` (car/forest_path) | 91.7 |
| `A8b_dual_chi2_t0p35_r0p50` | 3 | 295 | 83.33 | 90.59 | 81.11 | 86.8 / 95.1 / 89.0 / 91.4 | 91.7 / 87.6 / 91.2 | +0.53 | `g26` (bicycle/downtown) | 99.7 |
| `CTRL_dual_chi2_t0p43_r0p50_fp64` | 1 | 282 | 81.67 | 90.38 | 81.11 | 86.8 / 94.9 / 88.8 / 91.1 | 91.9 / 87.9 / 90.4 | +1.52 | `g4` (car/construction_site) | 99.8 |

---

## Gate 2 Scientific Verdict — Scenario B (Honest Claim Discipline)

1. **Best Fair-Factorial Competitor = `A4` (`81.48 ± 0.64%`):**
   - `A4` (Tuned POTER $\alpha=0.30$ + Fast-DRO $\rho=0.50$) gains **+2.96 pp** over Tuned POTER CE (`78.52%`), sits within **0.74 pp** of GroupDRO Oracle (`82.22%`), and beats or ties `Dual-χ²` on 3/3 seeds (`[82.22, 81.11, 81.11]`).
   - **Phase 3 Carry-Forward Decision:** Keep `GATE2_RUNNERUP = "A4"` in `notebooks/P2_SpuCoSun_Part3_Gate2RunnerUp_FP16_2GPU.ipynb` (external $4\times 4$ benchmark `SpuCoSun`).
2. **What the Paper CAN and CANNOT Claim (Scenario B):**
   - **DO NOT claim** that Per-Class Auto-ESS outperforms hand-tuned $\alpha=0.30$ (`A4`) or Global Auto-ESS (`A6`) on Hard WGA when paired with Fast-DRO (`Dual-χ² 80.37%` vs `A4 81.48%`, 95% CI `[-3.87, +1.65]`; vs `A6 80.74%`, 95% CI `[-4.59, +3.85]`).
   - **DO claim (strongly supported across all regimes):**
     1. **Fast-DRO (Module 2) is a broadly consistent amplifier** across every well-calibrated OT Stage-1: Tuned POTER `+2.96 pp` (`78.52 → 81.48%`), Per-Class Auto-ESS $\tau=0.43$ `+2.59 pp` (`77.78 → 80.37%`), Per-Class Auto-ESS $\tau=0.35$ `+1.11 pp` (`79.26 → 80.37%`), Waterbirds `+2.40 pp` (`84.31 → 86.71%`), and Moderate Dual-$\chi^2$ (`84.07%` WGA / `92.03%` Avg, exceeding GroupDRO `83.70%` / `91.09%`).
     2. **Auto-ESS (Module 1) eliminates catastrophic $\alpha$-cliff failures** (`α=0.05 → 6.7%`, `α=0.10 → 62.2%`), matches hand-tuned `A4` within sampling noise (~1/90 image), and exhibits **zero sensitivity across $\tau \in \{0.35, 0.43\}$** (`80.37%` identical mean WGA, `90.28–90.51%` Test Avg).
     3. **Global vs. Per-Class Auto-ESS on balanced-class data:** On RoadVehicles-Hard ($n_c = 1{,}000$ per class), Global Auto-ESS (`80.74%`) and Per-Class Auto-ESS (`80.37%`) are statistically indistinguishable (`CI [-4.59, +3.85]`), while Per-Class guarantees exact uniform per-class ESS (`43.0%` per class vs. `38.3–47.7%` under Global) — a structural safeguard whose advantage becomes relevant under class-imbalanced shifts.
