# Stop / Go Submission Gate Checklist — OT Diagnostics

**Date:** 09 Dec 2026  
**Manuscript:** `paper_ot_diagnostics/main.tex` (*Diagnosing Class-Balanced Optimal Transport Reweighting: Concentration, Coverage, and Temperature Selection*)  
**Current gate:** **GO (Scoped CORE B Submission Ready — 0-GPU Finalization Complete).**  
All verified evidence (P0/P1, E1 real-photo NICO++ B2, E2 temperature search/transfer, and CPU P0 $C_{\mathrm{ref}}$/RCC audit) is unified into a single audited 252-run ledger, compiled cleanly to **15 LNCS pages (`main.pdf`)** plus a **23-page companion (`extended.pdf`)**, and packaged into anonymized Overleaf and artifact bundles.

| # | Contract Clause (`CONTRACT.md` §7) | Status | Verified Artifact / Evidence |
|---:|---|---|---|
| 1 | **Unified Ledger & Numerical Parity** (all metrics mapped to artifacts & reproducible by script) | **PASS** | `revision_ot_diagnostics/evidence/unified_run_ledger.csv` (252 total runs: 225 P0/P1 + 9 E1 B2 + 9 E2 RV temp9 + 9 E2 B2 temp_search; 243 test-evaluated, 9 validation-only) & `unified_claim_audit.json` (0 numerical discrepancies). |
| 2 | **P1 Clean Confirmation Runs** (Block A pure FP16 CE-only; Block B/C/C+ disjoint 960/420, 300/300 epochs, SHA-256 locked) | **PASS** | `revision_ot_diagnostics/evidence/p1_verified_summary.csv` & `p1_paired_contrasts.json` (31/31 runs 300/300 epochs, 0 SHA mismatch, 0 ref/val-select source overlap). |
| 3 | **Honest Reporting of Mixed / Negative Contrasts** | **PASS** | Best-Val primary: `+7.41` pp truck-rare, `+3.70` pp car-rare (with negative seed `-2.22` pp and `-1.79` pp Avg), `+4.67` pp NICO++ B2, `-0.67` pp NICO++ parent; local tuning beats Matched by `+3.33` pp on truck-rare and loses by `-4.00` pp on B2. |
| 4 | **P0 CPU Audit of $C_{\mathrm{ref}}$ / RCC (Gate 1 & Gate 2)** | **PASS (Diagnostic Scope)** | `revision_ot_diagnostics/tests/test_rcc_gate1.py` + `test_p0_math_and_sampler.py` (**10/10 passed**). On real frozen scores at $\tau=0.43$, TV(`RCC`, `Global Matched`) is `0.44%` (truck-rare), `0.22%` (car-rare), and `1.19%` (B2) ($r \ge 0.9995$). Per Gate 2, RCC is retained as a pre-training diagnostic explaining when $C_{\mathrm{ref}}$ separates from $E/E_{\max}$ (`10.6–18.0%` TV under heterogeneous score dispersion) without redundant GPU training. |
| 5 | **Transparent Scope & Limitations** | **PASS** | Section 7 explicitly scopes primary contrasts as conditional on fixed Fast-DRO ($\rho=0.50$), documents three-seed uncertainty, shared test sets, finite-grid endpoints, and distinguishes verified RoadVehicles archive/split recovery from unverified upstream source-photo replay. |
| 6 | **LaTeX Compilation, Cross-References & Anonymization** | **PASS** | `main.pdf` (**15 pages**, LNCS target 14–15) and `extended.pdf` (**23 pages**) compiled cleanly via Tectonic with `0` missing refs (standalone & extended), `0` missing cites, `0` anonymization hits, and `0` table overflows. |
| 7 | **Anonymous Artifact & Overleaf Packages** | **PASS** | `paper_ot_diagnostics_coreb_overleaf.zip` & `revision_ot_diagnostics/anonymous_artifact_package.zip` generated and verified leak-free via `build_submission_packages.py`. |
| 8 | **Preservation of Original `v0_current_evidence`** | **PASS** | Full untouched backup retained at `revision_ot_diagnostics/v0_current_evidence/`. |

## Scoped Experiment Disposition (Explicitly Documented in Section 7)

| Item | Status | Disposition for Submission |
|---|---|---|
| E1: Severe real-photo allocation (NICO++ B2) | **COMPLETE** | Integrated in main text & unified ledger (`+4.67` pp WGA, `[+2, +6, +6]`; Worst-4 `+3.33` pp, CI `[2.62, 4.05]`). |
| E2: Validation-tuned & transferred temperature | **COMPLETE** | Integrated in Diagnostic 3 & unified ledger (`+3.33` pp on truck-rare; `-4.00` pp local / `-4.67` pp transfer on B2). |
| P0 RCC ($C_{\mathrm{ref}}$) CPU verification | **COMPLETE** | Integrated in Diagnostic 1 & Appendix Table (`tab:app_rcc_p0`). Gate 2 confirmed near-equivalence (`TV ≤ 1.19%`) on standardized OT caches; GPU training intentionally skipped. |
| E3 / E4 / E5 (additional $\tau$, CE-only 2×2 on truck-rare/B2, seeds 4–6) | **DEFERRED / SCOPED OUT** | Explicitly disclosed as open scope in Section 7 (existing CE-only contrasts on RV Hard `+15.56` pp and NICO++95 `+18.67` pp are retained with protocol labels; E4 notebook `build_e4_ce_notebook.py` kept ready if requested during rebuttal). |

### RoadVehicles Reconstruction Status (Verified Disclosure)
All 12,000 frozen RoadVehicles JPEG hashes and the exact 960-selection / 420-reference validation split (zero source overlap) are locally verified. Independent replay from original upstream photographs and mattes remains **blocked by missing historical assets** (unavailable original source images/mattes and unpinned BiRefNet checkpoint) and is stated transparently in Section 7 and Appendix.
