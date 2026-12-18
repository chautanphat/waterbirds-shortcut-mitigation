# Resource-Aware Experiment Plan: Dual-$\chi^2$ POTER Verification & Revision

**Baseline freeze:** Branch `method/dual-chi2-poter`, commit `2690e68d58f7ddf758e7c6a93debfb101db9b3a8` (plus uncommitted frozen Phase 3 artifacts audited in `audit_verification/results_audit.csv`).  
**Throughput basis (strictly measured from raw `test_eval.json` on Kaggle Tesla T4, FP16 AMP):**
- **NICO++95 (100 epochs, `N=9,717`, `bs=128`):** `64.8 min/run` (`38.3 s/ep`) $\Rightarrow$ `~32.4 min/run` wall time on Kaggle T4×2 (2 parallel workers).
- **RoadVehicles Hard (300 epochs, `N=4,000`, `bs=128`):** `96.3 min/run` (`18.9 s/ep`) $\Rightarrow$ `~48.2 min/run` wall time on T4×2.
- **RoadVehicles Moderate (300 epochs, `N=7,200`, `bs=128`):** `164.0 min/run` (`32.2 s/ep`) $\Rightarrow$ `~82.0 min/run` wall time on T4×2.
- **Waterbirds (300 epochs, `N=4,795`, `bs=128`):** `108.0 min/run` (`21.4 s/ep`) $\Rightarrow$ `~54.0 min/run` wall time on T4×2.
- **Feature-space post-hoc probes (`DFR^Val`, `AFR`):** `~0.5 min/run` on local CPU/RTX 4050.

---

## Pre-Execution Code Fixes (Gate A.5 — Mandatory Before Any New GPU Run)

1. **Fix `ZeroDivisionError` on `NaN` in `baselines/poter/scripts/fast_matrix_c_hard_worker.py:270`:**
   - Guard `if not torch.isfinite(loss_f64).all(): return per_sample_loss.mean(), 0.0, 0.0` (and assert `m_max >= 1`) so FP16 `GradScaler` cleanly skips overflow steps instead of crashing.
2. **Port patched shift-invariant FP64 `chi2_fast_dro_loss` into `baselines/poter/scripts/fast_waterbirds_worker.py:153-203`** (import directly from `fast_matrix_c_hard_worker.py` for single source of truth).
3. **Fix `config.json` logging in `fast_matrix_c_hard_worker.py:458,617`:** Set `"f_power": None` whenever `global_auto_ess_tau` is set, and log `"global_auto_ess_tau"` at top level.
4. **Add `--class-balanced` sampler flag** to `fast_nicopp_facts_worker.py` and `fast_matrix_c_hard_worker.py` (exact `1 / (K * n_y)` weights, zero OT) and a `--ref-distance-ess` option (simple cosine/Euclidean distance to per-class `Val-Ref` centroid + Auto-ESS, zero Sinkhorn OT) to cleanly run R02 controls.
5. **Re-run unit tests (`tests/test_dual_chi2_solvers.py` + `NaN`/`Inf` regression test)** and confirm 100% PASS.

---

## Gate B — Minimum Discriminating Controls (P0: Resolves R02 & R01 Confound on NICO++95)

**Goal:** Isolate (i) uniform class-mass balancing vs. OT geometry on real-photo NICO++95, (ii) standalone Fast-DRO vs. Dual-$\chi^2$, and (iii) matched realized Global ESS (`36.39%`) for Global Auto-ESS vs. Per-Class Auto-ESS.

**Frozen Protocol:** Exact NICO++95 manifest (`SHA-256 3c98c364fc076a58f5aa80d0f5be45cae2dd8f521b9a3e54e1532e5fe01dc0b1`), ResNet-50 `IMAGENET1K_V1`, SGD (`lr=1e-5, momentum=0.9, wd=1.0, bs=128, 100 ep`), FP16 AMP + patched FP64 Fast-DRO, `Val-Select` WGA checkpointing, seeds `{1, 2, 3}` (prespecified before running; retain all seeds).

### Priority Tier B1 (Minimum Viable Set — 12 runs, ~6.5h on Kaggle T4×2 = 1 session)
| ID | Offline Sampling Policy | Online Loss | Seeds | Purpose | Est. T4×2 Wall Time |
|---|---|---|---:|---|---:|
| **B1.1** | Uniform-over-classes (no OT) | CE | 1, 2, 3 | Isolates class-mass balancing alone on $3.87\times$-imbalanced NICO++95 | ~1.6 h |
| **B1.2** | Uniform-over-classes (no OT) | Fast-DRO ($\rho=0.50$) | 1, 2, 3 | **Primary OT-necessity control** against Dual-$\chi^2$ (`60.00%`) | ~1.6 h |
| **B1.3** | Uniform-over-samples (ERM) | Fast-DRO ($\rho=0.50$) | 1, 2, 3 | Missing standalone Fast-DRO cell in NICO++95 $2\times 2$ ablation | ~1.6 h |
| **B1.4** | Global Auto-ESS (**realized GlobESS = `36.39%`**) | Fast-DRO ($\rho=0.50$) | 1, 2, 3 | **Fixes R01 confound** (matches Per-Class's exact realized Global ESS) | ~1.6 h |

### Priority Tier B2 (Full Factorial Completion — 12 runs, ~6.5h on Kaggle T4×2 = 1 session)
| ID | Offline Sampling Policy | Online Loss | Seeds | Purpose | Est. T4×2 Wall Time |
|---|---|---|---:|---|---:|
| **B2.1** | Default POTER ($\alpha=0.10$) | Fast-DRO ($\rho=0.50$) | 1, 2, 3 | Tests whether Fast-DRO alone rescues collapsed $\alpha=0.10$ OT | ~1.6 h |
| **B2.2** | Tuned POTER ($\alpha=0.30$) | CE | 1, 2, 3 | Completes NICO++95 factorial row for A4 (`58.67%`) | ~1.6 h |
| **B2.3** | Global Auto-ESS ($\tau=0.4306$) | CE | 1, 2, 3 | Completes NICO++95 factorial row for A6 (`60.00%`) | ~1.6 h |
| **B2.4** | Non-OT Ref-Centroid Cosine Distance + Per-Class Auto-ESS ($\tau=0.4306$) | Fast-DRO ($\rho=0.50$) | 1, 2, 3 | Tests whether Sinkhorn OT geometry beats cheap reference-distance weighting using identical `Val-Ref` | ~1.6 h |

### Missing Local/Parity Cleanup (can run alongside B2)
- `RV Moderate FP16 Tuned POTER (α=0.30) seed 1` (1 run, ~2.7h single T4) — completes pure-FP16 3-seed baseline.
- `RV Hard` & `Moderate` AFR + `Waterbirds` Vanilla POTER seed 1: either commit raw `test_eval.json`/`test.csv` from local backup archives, or re-run clean local AFR (`~2 min` CPU) & 3-seed Waterbirds Vanilla POTER (`~2.7h` T4×2) so **zero** unverified rows remain in the paper.

### Gate B Stop/Go Criteria
- **OT Necessity:** If `B1.2` (Uniform-over-classes + Fast-DRO) comes within `≤ 2.0 pp` WGA of Dual-$\chi^2$ (`60.00%`) on NICO++95, **STOP claiming OT is indispensable on real-photo NICO++95**; reframe around regime dependence (OT strongly necessary on RV Hard: `+11.85 pp` over Fast-DRO Only, vs. class-balanced DRO competitive on NICO++95).
- **Per-Class vs. Global (Matched Realized ESS):** If `B1.4` matches or beats Dual-$\chi^2$ on both WGA and Avg, **STOP claiming Per-Class superiority on NICO++95**; proceed to Gate C only to test extreme controlled imbalance (`4:1`, `8:1`), or simplify claims to automatic ESS calibration.

---

## Gate C — Mechanism Controls (P0/P1: R01 Imbalance Sweep & R04 Controlled $M$-Sweep)

*Run ONLY after Gate B passes and only for claims the authors intend to retain.*

### C1 — Controlled Class-Imbalance Sweep (R01)
- **Construction:** Subsample RoadVehicles Hard (`4×8`) deterministically (fixed seed) into nested class-size ratios **1:1** (`[1000,1000,1000,1000]`), **2:1** (`[1000,750,625,500]`), **4:1** (`[1000,600,400,250]`), and **8:1** (`[1000,500,250,125]` — preserving conditional background proportions $P(b \mid y)$ as closely as integer rounding allows, with `min n_g >= 2`, keeping Val `1,920` and Test `2,880` identical; document total-$N$ reduction confounding explicitly).
- **Methods (3 seeds each, fixed $\rho=0.50$, fixed validation-only rule $\tau_{\text{pred}}$):**
  1. Class-balanced Fast-DRO (no OT)
  2. Fixed $\alpha=0.30$ + Fast-DRO
  3. Global Auto-ESS (matched realized Global ESS to Per-Class) + Fast-DRO
  4. Per-Class Auto-ESS + Fast-DRO
- **Metrics:** Actual per-class $\hat{\tau}_y$ spread, classwise $q_g$, $\mathrm{ESS}_g$, $M_{\text{eff},y}$, Test WGA, Test Avg, per-class recall, paired seed differences.
- **Cost:** 3 new imbalance levels (`2:1, 4:1, 8:1`, since `1:1` exists) × 4 methods × 3 seeds = 36 runs; because $N$ shrinks from `4,000` to `2,875 / 2,250 / 1,875`, average runtime is `~55 min/run` on T4 (`~16.5h` total on T4×2 = ~1.5 sessions).
- **Stop/Go:** If Per-Class does not show lower per-class collapse or higher WGA/stability than matched-ESS Global Auto-ESS at `4:1` and `8:1`, **drop all claims of Per-Class necessity** and recommend Global or Per-Class solely as automatic concentration calibration.

### C2 — Controlled Environment-Count $M$-Sweep (R04 — Optional if Retaining Causal $M$ Claim)
- **Construction:** RoadVehicles with $K=4$ fixed, $N_{\text{tr}} = 2{,}400$ (`600`/class) fixed, BG Bayes ceiling fixed at `80.0%`, sweeping $M \in \{2, 4, 6, 8\}$ over 2 predetermined environment subsets (for $M<8$) using identical source pool and identical compute (`300 ep`). Evaluate both **full-$M$ WGA** and **common-2-environment WGA** (to separate group-minimum mechanical shrinkage from true learning degradation), plus lower-tail 10th-percentile group accuracy.
- **Methods (3 seeds each):** ERM, Default POTER ($\alpha=0.10$), Dual-$\chi^2$ ($\tau_{\text{pred}}, \rho=0.50$).
- **Cost:** 3 new $M$ levels (`2, 4, 6`) × 3 methods × 3 seeds = 27 runs (`~58 min/run` at `N=2400` $\Rightarrow$ ~13h on T4×2).
- **Alternative (zero GPU cost):** Drop causal $M$-scaling claims entirely and frame the paper observationally over the evaluated multi-class shifts.

---

## Gate D — Generalization, Noise Robustness, and Stronger Baselines (P1: R08, R10, R11)

*Run only if Gate B/C confirm the core method value and compute budget remains.*

1. **NICO++95 Fast Baselines (R11):**
   - `DFR^Val` on NICO++95 ERM backbones (using `Val-Ref` 360 images only, zero `Val-Select` leakage): ~2 min local CPU/GPU once ERM checkpoints are available.
   - `JTT` on NICO++95 (3 seeds, `~6.5h` T4×2).
2. **Label-Noise Stress Test (R10):**
   - Dataset: RoadVehicles Hard (`N=4,000`), fixed symmetric label corruption masks at `0%, 10%, 20%` on **train labels only** (clean `Val-Ref`, `Val-Select`, `Test`; OT & class balancing use observed corrupted labels via `baselines/poter/noise.py`).
   - Methods: Default POTER ($\alpha=0.10$), Tuned POTER ($\alpha=0.30$), Auto-ESS Only ($\tau=0.43$), Dual-$\chi^2$ ($\tau=0.43, \rho=0.50$), Fast-DRO Only ($\rho=0.50$) × 3 seeds × 2 noise levels (`10%, 20%`) = 30 runs (`~24h` T4×2). Log weight/gradient fraction allocated to corrupted vs. clean samples.
   - **Alternative (zero GPU cost):** Explicitly restrict claims to the clean-label setting and retain the label-noise trade-off limitation.
3. **Second Independent Prospective Holdout for Frozen $\tau_{\text{pred}}$ (R08, R11):**
   - Run existing frozen `notebooks/P2_SpuCoSun_Part{1,2,3}_*.ipynb` ($4\times 4$ real-photo multi-class, disjoint `Val-Ref`/`Val-Select`, zero retuning of $\tau_{\text{pred}} = \min(0.50, 60M/\min_y n_y)$): 15 runs (`~12h` T4×2).
4. **Seed Expansion (R09):** Expand key contrasts (`Dual-χ²`, `A4`, `A6`, `B1.2`) on NICO++95 and RV Hard from `n=3` to `n=5` seeds (`+2` seeds each = `8` runs on NICO++95 ~4.3h T4×2; `6` runs on Hard ~4.8h T4×2).
5. **Separated-Reference Sensitivity Check on RV Hard (R05):** Split RV Val `1,920` into disjoint `Val-Ref` (`30`/group `[C]` = `420`) and `Val-Select` (`30`/group all 32 = `960`), run Dual-$\chi^2$ × 3 seeds (`~2.4h` T4×2) to verify no optimistic selection bias from `Ref ⊂ Val`.

---

## Mandatory Logging Policy for All New Runs
- Record per-seed `config.json`, `val.csv`, `test_eval.json`, `test_predictions.csv`, split `SHA-256`, git commit hash, achieved global & per-class ESS, `max_w`, runtime, and `fast_dro_kernel = FP64_shifted_guarded`.
- Append all runs (favorable or unfavorable) to `audit_verification/results_audit.csv` without cherry-picking.
