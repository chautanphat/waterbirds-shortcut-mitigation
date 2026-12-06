# Dual-$\chi^2$ POTER: Diagnosing and Stabilizing Optimal-Transport Reweighting under Multi-Class Spurious Correlations

Official code, diagnostic testbed (**RoadVehicles $4\times 8$**), audited experiment logs, solver unit tests, and Springer LNCS manuscript for **Dual-$\chi^2$ POTER**.

## Repository Structure

```text
POTER/
├── baselines/poter/                  # Core OT reweighting, Per-Class Auto-ESS, & Exact Fast-DRO workers
│   ├── ot_reweight.py                # Sinkhorn OT potentials + Per-Class Auto-ESS (brentq + fallback logging)
│   └── scripts/
│       ├── fast_matrix_c_hard_worker.py   # RoadVehicles trainer + shift-invariant FP64 exact Fast-DRO solver
│       └── fast_waterbirds_worker.py      # Waterbirds trainer (2x2 regression benchmark)
├── road_vehicles_4x8_poter/          # Leakage-safe RoadVehicles 4x8 (32-group) dataset generation pipeline
├── notebooks/                        # Self-contained Kaggle 2xT4 notebooks for all benchmarks & ablations
├── scripts/
│   ├── generate_dual_chi2_paper_figures.py   # Generates all 5 publication vector PDF/PNG figures from logs
│   ├── audit_paper_manifests_and_logs.py     # Reproduces manifest, Bayes ceiling, source reuse, & metric audits
│   ├── run_dfr_roadvehicles.py               # Canonical FP32 DFR^Val evaluation on RoadVehicles
│   ├── audit_roadvehicles_visual_quality.py  # Visibility & compositing quality audit
│   └── prepare_waterbirds.py                 # Waterbirds dataset preparation utilities
├── tests/
│   └── test_dual_chi2_solvers.py     # 13-case Fast-DRO vs CPU convex primal solver & 9-case Auto-ESS unit tests
├── results/                          # Lightweight audited JSON/CSV/PNG logs & revision_audit.md (no .pt weights)
│   ├── dual_chi2/                    # Matrix C-Hard & Waterbirds (tau=0.12, 0.18, 0.43) + revision_audit.md
│   ├── auto_ess_l1/                  # Module 1 (Per-Class Auto-ESS) ablations on Matrix C-Hard
│   ├── matrix_c_hard/                # 18-run Matrix C-Hard benchmark (ERM, POTER, GroupDRO)
│   ├── erm_roadvehicles/             # Matrix C-Moderate ERM 3-seed logs
│   ├── groupdro_roadvehicles/        # Matrix C-Moderate GroupDRO 3-seed logs
│   ├── poter_roadvehicles/           # Matrix C-Moderate POTER 3-seed logs
│   ├── poter_roadvehicles_ablation/  # Matrix C-Moderate alpha sharpness sweep
│   ├── dfr_roadvehicles/             # DFR^Val evaluation logs
│   └── poter/                        # Waterbirds vanilla POTER reproduction logs
├── paper_dual_chi2_poter/            # Complete Springer LNCS LaTeX manuscript (<15 pages) + supplementary.tex
├── configs/poter/                    # Reference Waterbirds POTER configuration
└── docs/                             # Research handoffs & experiment design records
```

## Key Verified Results (3-Seed Mean of Per-Seed WGA $\pm$ SD)

| Benchmark | Method | Train / Val Group Labels | Test Avg (%) | Test WGA (%) |
|---|---|---|---:|---:|
| **RoadVehicles Hard** ($4\times 8$, $80\%$ ceiling) | Plain ERM | No / Sel | $86.53 \pm 0.24$ | $63.70 \pm 2.31$ |
| | Default POTER ($\alpha=0.10$) | No / Ref+Sel | $87.42 \pm 0.30$ | $62.22 \pm 2.94$ |
| | Fast-DRO Only ($\rho=0.50$) | No / Sel | $87.50 \pm 0.37$ | $68.52 \pm 1.70$ |
| | Tuned POTER ($\alpha=0.30$) | No / Ref+Sel | $89.83 \pm 0.28$ | $78.52 \pm 1.28$ |
| | Auto-ESS Only ($\tau=0.43$) | No / Ref+Sel | $89.83 \pm 0.22$ | $77.78 \pm 1.11$ |
| | Auto-ESS Only ($\tau=0.35$) | No / Ref+Sel | $89.81 \pm 0.21$ | $79.26 \pm 1.70$ |
| | **Dual-$\chi^2$ POTER ($\tau=0.43, \rho=0.50$)** | **No / Ref+Sel** | **$90.28 \pm 0.23$** | **$80.37 \pm 1.28$** |
| | Plain ERM + AFR (GLF) | No / Bal. Val | $90.16 \pm 0.35$ | $82.22 \pm 1.11$ |
| | $\text{DFR}^{\text{Val}}$ (ERM-best) | No / Bal. Val | $90.29$ | $82.96 \pm 1.28$ |
| | GroupDRO (Oracle) | **Yes** / Sel | $89.34 \pm 0.27$ | $82.22 \pm 0.00$ |
| **Waterbirds** ($2\times 2$, $95\%$ shortcut) | Vanilla POTER ($\alpha=0.10$, paper) | No / Ref+Sel | NR | $90.9 \pm 0.3$ |
| | **Dual-$\chi^2$ POTER ($\tau=0.12, \rho=0.50$)** | **No / Ref+Sel** | **$96.95$ (Adj) / $94.38$** | **$90.50 \pm 0.16$** |

## Quick Verification

```bash
pip install -r requirements.txt

# 1. Run Auto-ESS & Exact Mini-Batch Fast-DRO unit tests (vs CPU convex primal solver)
python tests/test_dual_chi2_solvers.py

# 2. Regenerate all 5 publication vector figures directly from results/ logs
python scripts/generate_dual_chi2_paper_figures.py
```

## Notes for GitHub & Large Files
- Local datasets (`data/`), model checkpoints (`*.pt`, `*.pth`), and archive bundles (`*.zip`) are excluded via `.gitignore`.
- All reported tables, figures, and audits trace directly to lightweight JSON/CSV logs preserved under `results/`.
