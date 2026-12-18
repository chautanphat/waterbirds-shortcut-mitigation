"""Build verified, anonymized submission packages for Direction 1 (paper_ot_diagnostics):
  1. paper_ot_diagnostics_coreb_overleaf.zip (clean Overleaf source bundle)
  2. revision_ot_diagnostics/anonymous_artifact_package.zip (anonymous code + frozen scores + ledgers + traces)
"""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper_ot_diagnostics"
REV = ROOT / "revision_ot_diagnostics"
EV = REV / "evidence"

FORBIDDEN_STRINGS = [
    "Nguyen Phu Trong",
    "N. P. Trong",
    "nptrong2530",
    "University of Science",
    "Vietnam National University",
    "chautanphat",
    "KonTum01",
]


def check_text_anonymity(text: str, label: str) -> list[str]:
    hits = [s for s in FORBIDDEN_STRINGS if s in text]
    return [f"{label}: contains '{s}'" for s in hits]


def build_overleaf_zip() -> dict:
    out_zip = ROOT / "paper_ot_diagnostics_coreb_overleaf.zip"
    figs_needed = [
        "attainable_ess.pdf",
        "fig3_32group_source_audit.pdf",
        "conflict_enrichment.pdf",
        "fig1_too_sharp_too_flat.pdf",
        "fig2_paired_sweep_and_blocks.pdf",
        "b2_score_sweep.pdf",
    ]
    top_files = ["main.tex", "extended.tex", "llncs.cls", "splncs04.bst", "references.bib"]
    anon_issues = []
    added = []

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in top_files:
            p = PAPER / fn
            assert p.is_file(), f"Missing {p}"
            if p.suffix in {".tex", ".bib"}:
                anon_issues.extend(check_text_anonymity(p.read_text(encoding="utf-8", errors="ignore"), fn))
            zf.write(p, arcname=fn)
            added.append(fn)
        for p in sorted((PAPER / "sections").glob("*.tex")):
            arc = f"sections/{p.name}"
            anon_issues.extend(check_text_anonymity(p.read_text(encoding="utf-8", errors="ignore"), arc))
            zf.write(p, arcname=arc)
            added.append(arc)
        for fn in figs_needed:
            p = PAPER / "figures" / fn
            assert p.is_file(), f"Missing figure {p}"
            arc = f"figures/{fn}"
            zf.write(p, arcname=arc)
            added.append(arc)

    assert not anon_issues, f"Anonymization issues in Overleaf ZIP: {anon_issues}"
    return {
        "path": str(out_zip.relative_to(ROOT)).replace("\\", "/"),
        "file_count": len(added),
        "size_bytes": out_zip.stat().st_size,
        "anonymization_issues": anon_issues,
    }


def build_anonymous_artifact_zip() -> dict:
    out_zip = REV / "anonymous_artifact_package.zip"
    readme = """# Anonymous Supplementary Artifact Package
## Diagnosing Class-Balanced Optimal Transport Reweighting: Concentration, Coverage, and Temperature Selection

### Contents
- `code/ot_reweight.py`: Reference implementation of Global Nominal, Global Matched, Per-Class ESS, Fixed-Temperature, and Reference-Relative Concentration Calibration (`RCC` / `C_ref`).
- `tests/`: Unit tests verifying classical stratified ESS identities, source occupancy Monte Carlo parity (`test_p0_math_and_sampler.py`), and `C_ref` / RCC Gate 1 theoretical properties (`test_rcc_gate1.py`).
- `scripts/`: CPU-only verification, frozen-score sweep, conflict-enrichment, and unified ledger scripts.
- `frozen_scores/`: Canonical frozen NICO++ B2 OT score cache (`b2_ot_scores.npz`), manifest, and protocol lock.
- `evidence/`: Unified 252-run ledger (`unified_run_ledger.csv`), automated claim parity & LaTeX audit (`unified_claim_audit.json`), P1 verified summaries & paired contrasts, and full CPU P0 RCC audit tables.
- `runs/`: Saved per-run configs, sampling probabilities, validation traces, test evaluations, and test predictions for clean RoadVehicles 8x (truck-rare, car-rare, temperature grid) and NICO++ B2 (E1 calibration and E2 temperature search/transfer).

### Quick CPU Verification
```bash
pytest tests/test_p0_math_and_sampler.py tests/test_rcc_gate1.py -v
```

### Data Provenance & Reproducibility Boundary
- All 12,000 frozen RoadVehicles JPEG hashes and the exact source-disjoint 960-selection / 420-reference validation split have been verified locally.
- Independent replay of RoadVehicles composites from original upstream photographs/mattes remains unresolved due to unavailable historical source assets and an unpinned BiRefNet checkpoint.
"""
    files_map: list[tuple[Path, str]] = [
        (ROOT / "baselines/poter/ot_reweight.py", "code/ot_reweight.py"),
        (REV / "tests/test_p0_math_and_sampler.py", "tests/test_p0_math_and_sampler.py"),
        (REV / "tests/test_rcc_gate1.py", "tests/test_rcc_gate1.py"),
        (REV / "run_p0_rcc_gate2_audit.py", "scripts/run_p0_rcc_gate2_audit.py"),
        (REV / "audit_conflict_mass.py", "scripts/audit_conflict_mass.py"),
        (REV / "handoff_score_sweep.py", "scripts/handoff_score_sweep.py"),
        (REV / "figure_attainable_ess.py", "scripts/figure_attainable_ess.py"),
        (REV / "extracted/nico_b2_e1/b2_ot_scores.npz", "frozen_scores/b2_ot_scores.npz"),
        (REV / "extracted/nico_b2_e1/b2_manifest.csv", "frozen_scores/b2_manifest.csv"),
        (REV / "extracted/nico_b2_e1/b2_protocol.json", "frozen_scores/b2_protocol.json"),
        (ROOT / "road_vehicles_4x8_poter/specs/reference_group_roles.csv", "specs/reference_group_roles.csv"),
    ]

    evidence_files = [
        "unified_run_ledger.csv",
        "unified_claim_audit.json",
        "p1_verified_summary.csv",
        "p1_paired_contrasts.json",
        "p1_manifest_lock.json",
        "p0_rcc_real_benchmarks.csv",
        "p0_rcc_pairwise_diff.csv",
        "p0_rcc_controlled_sweeps.csv",
        "p0_rcc_replication_audit.csv",
        "p0_rcc_gate2_summary.json",
        "offline_sampler_diagnostics.csv",
        "handoff_b2_score_sweep.csv",
        "handoff_lower_tail.csv",
        "handoff_main_results.csv",
        "handoff_validation_ties.csv",
        "split_audit.json",
    ]
    for fn in evidence_files:
        p = EV / fn
        if p.is_file():
            files_map.append((p, f"evidence/{fn}"))

    # Add run directories (skipping large checkpoints if any)
    run_roots = [
        (REV / "extracted/nico_b2_e1/runs", "runs/nico_b2_e1"),
        (REV / "extracted/nico_b2_e2/runs", "runs/nico_b2_e2"),
        (REV / "extracted/blockc_temp9/summaries", "runs/rv_truck_rare_temp9/summaries"),
        (REV / "extracted/blockc_temp9/runs", "runs/rv_truck_rare_temp9/runs"),
        (REV / "p1_runs/block_c_bundle/runs/block_c_8x_truck_rare", "runs/rv_clean_8x_truck_rare"),
        (REV / "p1_runs/block_a_cplus_bundle/runs/block_cplus_8x_car_rare", "runs/rv_clean_8x_car_rare"),
    ]
    allowed_exts = {".csv", ".json", ".txt"}
    for src_root, arc_prefix in run_roots:
        if not src_root.is_dir():
            continue
        for p in sorted(src_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in allowed_exts:
                rel = p.relative_to(src_root).as_posix()
                files_map.append((p, f"{arc_prefix}/{rel}"))

    # Also include B2 E1/E2 summary CSVs/JSONs
    for sub in ["nico_b2_e1", "nico_b2_e2"]:
        sdir = REV / "extracted" / sub
        for fn in ["test_results.csv", "validation_summary.csv", "paired_contrasts.csv", "b2_protocol.json", "b2_selection.json"]:
            p = sdir / fn
            if p.is_file():
                files_map.append((p, f"runs/{sub}/{fn}"))

    anon_issues = []
    seen_arcs = set()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", readme)
        seen_arcs.add("README.md")
        for src, arc in files_map:
            if arc in seen_arcs or not src.is_file():
                continue
            seen_arcs.add(arc)
            if src.suffix.lower() in {".py", ".md", ".txt", ".json", ".csv"}:
                txt = src.read_text(encoding="utf-8", errors="ignore")
                anon_issues.extend(check_text_anonymity(txt, arc))
            zf.write(src, arcname=arc)

    assert not anon_issues, f"Anonymization issues in artifact ZIP: {anon_issues}"
    return {
        "path": str(out_zip.relative_to(ROOT)).replace("\\", "/"),
        "file_count": len(seen_arcs),
        "size_bytes": out_zip.stat().st_size,
        "anonymization_issues": anon_issues,
    }


def main():
    ov = build_overleaf_zip()
    art = build_anonymous_artifact_zip()
    report = {"overleaf_zip": ov, "anonymous_artifact_zip": art}
    (EV / "submission_packages_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
