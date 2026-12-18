# Phase 3 External Multi-Class Validation — NICO++95 (FACTS, ICCV 2023) Verified Results

**Date:** 2026-12-07  
**Source Archives (Desktop, 3 ZIPs extracted to `results/dual_chi2/external_nicopp95/`):**
1. `P2-NICOpp95-Part1-ERM-POTER-backup.zip` (`erm_s{1,2,3}`, `poter_a0p10_s{1,2,3}`)
2. `P2-NICOpp95-Part2-AutoESS-DualChi2-backup.zip` (`auto_ess_prospective_s{1,2,3}`, `dual_chi2_prospective_s{1,2,3}`)
3. `P2-NICOpp95-Part3-Factorial-Oracle-backup.zip` (`A4_tuned_a0p30_dro_s{1,2,3}`, `A6_global_ess_dro_s{1,2,3}`, `groupdro_oracle_s{1,2,3}`)

---

## 1. Benchmark & Integrity Verification

- **Dataset:** **NICO++95 (FACTS, ICCV 2023)** — 100% real-world photographs ($K=6$ superclasses $\times$ $M=6$ shared contexts = **36 groups**).
- **Manifest SHA-256 (identical across all 3 Parts & 21/21 runs):** `3c98c364fc076a58f5aa80d0f5be45cae2dd8f521b9a3e54e1532e5fe01dc0b1` (**PASS**).
- **Split protocol (0% leakage):**
  - **Train:** $9{,}717$ images, **Background Bayes ceiling = `95.16%`**, strong natural class imbalance (**`3.87×`**):
    `mammals`: `3,232`, `birds`: `1,658`, `landways`: `1,440`, `waterways`: `1,390`, `airways`: `1,161`, `plants`: `836`.
  - **Val-Ref (OT reference, conflicting cells):** balanced `10`/group (`300` conflicting images across 30 `[C]` cells).
  - **Val-Select (checkpointing):** balanced `10`/group (`360` images, strictly disjoint from Val-Ref and Test).
  - **Test:** balanced `50`/group $\times 36$ = **`1,800` images** (evaluated once on `best_validation.pt`).
- **Frozen Prospective $\tau_{\text{pred}}$ (0% manual tuning):**
  $$\tau_{\text{pred}} = \min\!\left(0.50,\; \frac{60 \cdot M}{\min_y n_y}\right) = \min\!\left(0.50,\; \frac{60 \times 6}{836}\right) = \mathbf{0.4306}.$$
- **Optimizer (matched to FACTS ICCV 2023 & RoadVehicles/Waterbirds):** ImageNet ResNet-50, SGD (`lr=1e-5`, `momentum=0.9`, `wd=1.0`, `bs=128`, `100 epochs`, pure FP16 AMP + shift-invariant FP64 exact Fast-DRO).

---

## 2. Stage-1 OT Weight Diagnostics (Natural 3.87× Class Imbalance)

| Stage-1 Weighting | Global ESS (%) | Min Proxy ($\mathrm{ESS}_y / 6$) | `[C]/[A]` Ratio | Per-Class ESS% (`Mam / Bir / Pla / Air / Wat / Lan`) |
|---|---:|---:|---:|---|
| Vanilla POTER ($\alpha=0.10$) | 9.94% | **11.74** *(red zone $<18$)* | 3.67× | `4.6 / 4.2 / 23.9 / 19.0 / 12.9 / 11.1` *(19.7 pp spread)* |
| Tuned POTER ($\alpha=0.30$) | 50.27% | 96.72 | 1.92× | `46.2 / 46.9 / 69.4 / 62.2 / 63.3 / 59.4` *(23.2 pp spread)* |
| Global Auto-ESS ($\tau=0.4306$) | 43.06% | 87.46 | 2.06× | `37.8 / 36.2 / 62.8 / 55.5 / 55.7 / 50.6` *(26.6 pp spread)* |
| **Per-Class Auto-ESS ($\tau=0.4306$)** | 36.39% | **60.00** *(exact target)* | **2.26×** | **`43.1 / 43.1 / 43.1 / 43.1 / 43.1 / 43.1`** *(0.0 pp spread)* |

---

## 3. Aggregate Results (Mean ± SD across 3 Seeds, %)

| Method (NICO++95, 3 seeds) | Train Grp | Val WGA | Test Avg (Mean ± SD) | Test WGA (Mean ± SD) | Per-Seed WGA | `[A]` / `[C]` | Gap `A−C` | Per-Class Recall (`M/B/P/A/W/L`) |
|---|---:|---:|---:|---:|---|---|---:|---|
| Plain ERM | No | 30.00% | 75.33 ± 0.35% | 32.67 ± 3.06% | `[36.0, 30.0, 32.0]` | 95.2 / 71.4 | +23.87 | `89.9/68.7/58.4/72.2/84.0/78.8` |
| Vanilla POTER ($\alpha=0.10$) | No | 16.67% | 76.22 ± 0.20% | 32.67 ± 1.15% | `[34.0, 32.0, 32.0]` | 81.7 / 75.1 | +6.53 | `83.6/67.9/85.1/46.6/90.2/84.0` |
| Auto-ESS Only ($\tau_{\text{pred}}=0.4306$) | No | 40.00% | 82.56 ± 1.13% | 51.33 ± 3.06% | `[54.0, 48.0, 52.0]` | 93.7 / 80.3 | +13.33 | `85.4/82.2/85.6/67.8/89.0/85.3` |
| `A4`: Tuned POTER ($\alpha=0.30$) + Fast-DRO | No | 66.67% | 85.61 ± 0.87% | 58.67 ± 1.15% | `[58.0, 58.0, 60.0]` | 97.3 / 83.3 | +14.07 | `87.6/83.6/90.3/79.3/88.4/84.4` |
| `A6`: Global Auto-ESS ($\tau_{\text{pred}}$) + Fast-DRO | No | 66.67% | 85.93 ± 0.80% | **60.00 ± 0.00%** | `[60.0, 60.0, 60.0]` | 97.2 / 83.7 | +13.56 | `88.2/83.6/90.3/79.4/89.0/85.0` |
| **Dual-$\chi^2$ POTER ($\tau_{\text{pred}}=0.4306, \rho=0.50$)** | **No** | **66.67%** | **86.35 ± 0.22%** | **60.00 ± 0.00%** | `[60.0, 60.0, 60.0]` | **96.9 / 84.2** | **+12.64** | **`87.9/84.2/91.7/79.2/90.0/85.1`** |
| GroupDRO (Oracle, 36g Train) | **Yes** | 70.00% | 86.37 ± 0.58% | 68.67 ± 1.15% | `[68.0, 70.0, 68.0]` | 89.9 / 85.7 | +4.22 | `88.1/80.9/92.0/81.9/87.3/88.0` |

---

## 4. Paired Contrasts (`Dual-χ² − Method`, 3 Seeds, 95% $t$-CI, $df=2$)

| Comparison | $\Delta$ Test WGA | Per-Seed $\Delta$WGA | 95% $t$-CI | $\Delta$ Test Avg |
|---|---:|---|---|---:|
| Dual-$\chi^2$ − Plain ERM | **+27.33 pp** | `[+24.0, +30.0, +28.0]` | `[+19.74, +34.92]` ($p<0.05$) | **+11.02 pp** |
| Dual-$\chi^2$ − Vanilla POTER ($\alpha=0.10$) | **+27.33 pp** | `[+26.0, +28.0, +28.0]` | `[+24.46, +30.20]` ($p<0.05$) | **+10.13 pp** |
| Dual-$\chi^2$ − Auto-ESS Only ($\tau_{\text{pred}}$) | **+8.67 pp** | `[+6.0, +12.0, +8.0]` | `[+1.08, +16.26]` ($p<0.05$) | **+3.80 pp** |
| Dual-$\chi^2$ − `A4` (Tuned $\alpha=0.30$ + Fast-DRO) | **+1.33 pp** | `[+2.0, +2.0, 0.0]` | `[-1.54, +4.20]` | **+0.74 pp** |
| Dual-$\chi^2$ − `A6` (Global Auto-ESS + Fast-DRO) | +0.00 pp | `[0.0, 0.0, 0.0]` | `[0.00, 0.00]` | **+0.43 pp** |
| Dual-$\chi^2$ − GroupDRO (Oracle) | −8.67 pp | `[-8.0, -10.0, -8.0]` | `[-11.54, -5.80]` | −0.02 pp |

---

## 5. Per-Seed Table (All 21 Runs)

| Method | Seed | Best Ep | Val WGA | Test Avg | Test WGA | `[A]` | `[C]` | Gap | Worst Group | Min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `erm` | 1 | 89 | 30.0 | 75.72 | 36.0 | 96.33 | 71.60 | +24.73 | `g12` (plants/rock, `[C]`) | 64.8 |
| `erm` | 2 | 74 | 30.0 | 75.22 | 30.0 | 94.00 | 71.47 | +22.53 | `g12` (plants/rock, `[C]`) | 64.6 |
| `erm` | 3 | 74 | 30.0 | 75.06 | 32.0 | 95.33 | 71.00 | +24.33 | `g12` (plants/rock, `[C]`) | 64.5 |
| `poter_a0p10` | 1 | 96 | 20.0 | 76.06 | 34.0 | 81.67 | 74.93 | +6.73 | `g23` (airways/autumn, `[C]`) | 64.3 |
| `poter_a0p10` | 2 | 75 | 20.0 | 76.17 | 32.0 | 82.67 | 74.87 | +7.80 | `g23` (airways/autumn, `[C]`) | 65.0 |
| `poter_a0p10` | 3 | 96 | 10.0 | 76.44 | 32.0 | 80.67 | 75.60 | +5.07 | `g23` (airways/autumn, `[C]`) | 64.8 |
| `auto_ess_prospective` | 1 | 98 | 40.0 | 82.94 | 54.0 | 94.00 | 80.73 | +13.27 | `g22` (airways/water, `[C]`) | 67.5 |
| `auto_ess_prospective` | 2 | 78 | 40.0 | 81.28 | 48.0 | 92.33 | 79.07 | +13.27 | `g23` (airways/autumn, `[C]`) | 65.4 |
| `auto_ess_prospective` | 3 | 96 | 40.0 | 83.44 | 52.0 | 94.67 | 81.20 | +13.47 | `g22` (airways/water, `[C]`) | 65.7 |
| `dual_chi2_prospective` | 1 | 90 | 60.0 | 86.61 | 60.0 | 96.33 | 84.67 | +11.67 | `g34` (landways/water, `[C]`) | 65.8 |
| `dual_chi2_prospective` | 2 | 84 | 70.0 | 86.22 | 60.0 | 96.67 | 84.13 | +12.53 | `g34` (landways/water, `[C]`) | 68.0 |
| `dual_chi2_prospective` | 3 | 85 | 70.0 | 86.22 | 60.0 | 97.67 | 83.93 | +13.73 | `g22` (airways/water, `[C]`) | 67.8 |
| `A4_tuned_a0p30_dro` | 1 | 69 | 60.0 | 84.67 | 58.0 | 96.33 | 82.33 | +14.00 | `g22` (airways/water, `[C]`) | 63.3 |
| `A4_tuned_a0p30_dro` | 2 | 80 | 70.0 | 85.78 | 58.0 | 97.33 | 83.47 | +13.87 | `g34` (landways/water, `[C]`) | 63.2 |
| `A4_tuned_a0p30_dro` | 3 | 95 | 70.0 | 86.39 | 60.0 | 98.33 | 84.00 | +14.33 | `g22` (airways/water, `[C]`) | 63.2 |
| `A6_global_ess_dro` | 1 | 69 | 60.0 | 85.00 | 60.0 | 95.67 | 82.87 | +12.80 | `g22` (airways/water, `[C]`) | 63.1 |
| `A6_global_ess_dro` | 2 | 99 | 70.0 | 86.39 | 60.0 | 97.67 | 84.13 | +13.53 | `g34` (landways/water, `[C]`) | 63.4 |
| `A6_global_ess_dro` | 3 | 95 | 70.0 | 86.39 | 60.0 | 98.33 | 84.00 | +14.33 | `g34` (landways/water, `[C]`) | 63.3 |
| `groupdro_oracle` | 1 | 89 | 70.0 | 86.56 | 68.0 | 89.67 | 85.93 | +3.73 | `g22` (airways/water, `[C]`) | 63.1 |
| `groupdro_oracle` | 2 | 99 | 70.0 | 86.83 | 70.0 | 91.00 | 86.00 | +5.00 | `g22` (airways/water, `[C]`) | 63.0 |
| `groupdro_oracle` | 3 | 79 | 70.0 | 85.72 | 68.0 | 89.00 | 85.07 | +3.93 | `g22` (airways/water, `[C]`) | 62.7 |

---

## 6. Key Scientific Verdicts (External Real-Photo Multi-Class Confirmation)

1. **Default POTER ($\alpha=0.10$) transfer collapse independently replicated on real-world $6\times 6$ photos:** Global ESS `9.94%` yields `MinProxy(ESS_y/6) = 11.74` (deep inside the `<18` collapse zone) and `4.2–4.6%` ESS on `birds`/`mammals`, collapsing Val WGA to `16.67%`, Test WGA to `32.67%` (no gain over ERM `32.67%`), and `airways` recall to `46.6%`.
2. **Prospective validation of frozen heuristic $\tau_{\text{pred}} = \min(0.50, 60M/\min_y n_y) = 0.4306$ (0% tuning):**
   - Module 1 (`Auto-ESS Only`) jumps **+18.67 pp** WGA (`32.67% → 51.33%`) and `+6.34 pp` Avg (`76.22% → 82.56%`).
   - Adding Module 2 (`Fast-DRO, ρ=0.50`) adds a statistically significant **+8.67 pp** WGA (`51.33% → 60.00 ± 0.00%`, 95% CI `[+1.08, +16.26]`, $p<0.05$) and **+3.80 pp** Avg (`82.56% → 86.35 ± 0.22%`), closing **76% of the ERM-to-GroupDRO WGA gap** (`+27.33 / +36.00 pp`) and **matching GroupDRO Oracle's Test Avg (`86.35%` vs. `86.37%`)** with zero training group labels.
3. **Imbalanced-class advantage over fixed $\alpha=0.30$ (`A4`) and Global Auto-ESS (`A6`):**
   - Fixed $\alpha=0.30$ (`A4`, the Gate 2 winner on balanced RoadVehicles Hard) drifts under NICO++95's `3.87×` class imbalance (`46.2%–69.4%` per-class ESS, `C/A = 1.92×`), dropping below prospective Dual-$\chi^2$ (`58.67 ± 1.15%` vs `60.00 ± 0.00%` WGA, `85.61%` vs `86.35%` Avg, `+14.07` vs `+12.64 pp` shortcut gap).
   - Global Auto-ESS (`A6`) lets per-class ESS diverge by `26.6 pp` (`36.2%` on `birds` vs `62.8%` on `plants`), tying Dual-$\chi^2$ on WGA (`60.00%`) while trailing on Test Avg (`85.93 ± 0.80%` vs `86.35 ± 0.22%`, 3.6× higher SD), `[C]` mean (`83.7%` vs `84.2%`), and shortcut gap (`+13.56` vs `+12.64 pp`).
