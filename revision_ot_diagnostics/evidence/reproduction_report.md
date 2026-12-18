# P0 Reproduction & Verification Report — OT Diagnostics

- **Git HEAD:** `2690e68d58f7ddf758e7c6a93debfb101db9b3a8`
- **Python:** `3.10.22`
- **Unique completed runs inventoried:** `194` (`194` with raw `test_predictions.csv` cross-checked against `test_eval.json`)
- **Max recomputation discrepancy (CSV vs JSON):** `0.000044` pp (`0` mismatches > 0.01 pp)
- **Missing planned Block A run recorded:** `dual_chi2/matrix_c_moderate/poter_tuned_f0p30_s1` (FP16, CE-only, `fast_dro_rho=0` — verified against `poter_tuned_f0p30_s2/config.json`)

## 1. Split & Source-Disjointness Audit
- **RoadVehicles total:** `12000` (`7200` train / `1920` val / `2880` test).
- **Cross-split overlaps (all 6 source/hash keys):** `{'img_id': 0, 'candidate_id': 0, 'output_sha256': 0, 'foreground_source_image_id': 0, 'foreground_instance_id': 0, 'background_source_id': 0}` (**PASS: 0 overlaps**).
- **Proposed Disjoint Val Split (`proposed_validation_split.csv`, SHA-256 `029b495e8cdd018c...`):**
  - Selection pool: `960` (exact `30`/group across all 32 groups).
  - Reference pool: `960` (`420` conflicting OT reference images = exact `30`/group across 14 conflicting cells).
  - Source overlaps between Reference Pool and Selection Pool: `{'foreground_source_image_id': 0, 'foreground_instance_id': 0, 'background_source_id': 0, 'output_sha256': 0}` (**PASS: 0 overlaps**).

## 2. Predeclared Block C Rare-Class Selection (By Pool Capacity Only — Zero WGA Peeking)

Evaluated permutations of `(125, 375, 500, 1000)` against the 7,200-image Moderate train pool cell capacities:

| Candidate | Totals (`car, moto, truck, bike`) | Rare / Major | Feasible? | Min Cell Slack | BG Ceiling (%) |
|---|---|---|---:|---:|---:|
| `moto_rare_bike_major` | `[500, 125, 375, 1000]` | `motorcycle` / `bicycle` | `True` | `62` | `82.95%` |
| `truck_rare_bike_major` | `[500, 375, 125, 1000]` | `truck` / `bicycle` | `True` | `62` | `85.20%` |
| `moto_rare_truck_major` | `[375, 125, 1000, 500]` | `motorcycle` / `truck` | `True` | `10` | `83.75%` |
| `truck_rare_moto_major` | `[375, 1000, 125, 500]` | `truck` / `motorcycle` | `True` | `20` | `85.00%` |
| `moto_rare_car_major` | `[1000, 125, 500, 375]` | `motorcycle` / `car` | `True` | `4` | `80.40%` |
| `truck_rare_car_major` | `[1000, 500, 125, 375]` | `truck` / `car` | `True` | `4` | `80.55%` |

**Locked Block C Preselection (capacity & BG-ceiling tie-break only — zero WGA peeking):**
- All six permutations are feasible; the two candidates with maximum minimum-cell slack (`min_slack = 62`) are `moto_rare_bike_major` (`BG ceiling = 82.95%`) and `truck_rare_bike_major` (`BG ceiling = 85.20%`).
- Breaking the slack tie purely by closest background Bayes ceiling to original 8x (`88.40%`) selects **`truck_rare_bike_major`** (`car=500, motorcycle=375, truck=125, bicycle=1000`, `min_slack = 62`, `BG ceiling = 85.20%`), preserving the exact multiset `{125, 375, 500, 1000}` (`HM/AM = 0.58536585`, matched global target `= 25.17073%`, feasible ceiling `= 58.53659%`).

## 3. Verified Core Claims Ledger

- **`C1_8x_matched_vs_nominal` (RV_Imbalance_8x):** Matched=64.07+-2.57% vs Nominal=58.15+-0.64%; paired delta=+5.93 pp [3.33, 6.67, 7.78] (exploratory p=0.0472)  
  *Guardrail:* Legacy 840/1920 val overlap; requires Block C independent clean confirmation; do not claim phase transition.
- **`C2_8x_perclass_vs_nominal` (RV_Imbalance_8x):** PerClass=64.44+-1.11% vs Nominal=58.15+-0.64%; paired delta=+6.30 pp [5.56, 5.56, 7.78] (exploratory p=0.0136)  
  *Guardrail:* Legacy 840/1920 val overlap; same-manifest only.
- **`C3_8x_perclass_vs_matched` (RV_Imbalance_8x):** PerClass=64.44% vs Matched=64.07%; paired delta=+0.37 pp [2.22, -1.11, 0.0] (p=0.7418)  
  *Guardrail:* Similar observed means; 3 seeds do NOT establish equivalence.
- **`C4_8x_context_baselines` (RV_Imbalance_8x):** ERM=0.00%; CB+DRO=32.22+-3.85% (PerClass-CB=+32.22 pp, p=0.0074); Tuned_a030+DRO=61.11+-2.94%  
  *Guardrail:* Bundled context comparison; do not attribute ERM->PerClass solely to ESS calibration.
- **`C5_8x_g4_coverage_vs_wga` (RV_Imbalance_8x):** g4 expected unique images/epoch: GlobalNom=1.941 vs PerClass=1.851, while WGA drops 64.44% -> 58.15% (-6.30 pp)  
  *Guardrail:* Shows coverage can increase while WGA decreases; does NOT prove causal mediation.
- **`C6_hard_ce_source_and_32group_tradeoff` (RV_Hard):** Groups improved/declined=17/15; car/downtown (g2, n=190): u_img 14.0 -> 85.3, acc 62.22% -> 82.59% (+20.37 pp); total u_fg_src 755.3 -> 1747.7  
  *Guardrail:* Observational whole-policy contrast on legacy split; does NOT prove coverage causally drives WGA.
- **`C7_nicopp95_external_context` (NICO++95_FACTS):** POTER_a010=32.67+-1.15%; CB+DRO=46.67+-1.15%; GlobalMatched+DRO=59.33+-1.15%; GlobalNom+DRO=60.00+-0.00%; PerClass+DRO=60.00+-0.00% (Avg 86.35%); AFR_GLF=67.33+-1.15%  
  *Guardrail:* Derived FACTS split (not official NICO++ leaderboard); +27.33 pp vs default POTER is bundled (Auto-ESS + Fast-DRO); disclose distinct supervision for AFR.

## 4. P0 Gate Status
- **PASS:** All 8 P0 artifacts generated (`run_registry.csv`, `claim_evidence.csv`, `split_audit.json`, `metrics_by_seed.csv`, `weight_diagnostics.parquet`, `group_metrics.csv`, `source_occupancy.csv`, `reproduction_report.md`) and 5/5 math/sampler/occupancy unit tests passed. Ready to freeze P1 manifests and generate P1 Kaggle 2×T4 notebooks.
