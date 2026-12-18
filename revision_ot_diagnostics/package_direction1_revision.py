"""Build versioned LaTeX and standalone CPU replication archives."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from build_submission_packages import check_text_anonymity
from audit_abc_experiments import EXPECTED_ZIP_HASHES, INCOMING
from render_assignment_revision import ZIP_HASHES
from audit_spawrious import ARCHIVE as SPAWRIOUS
from reproduce_direction1 import table1_predictions
from run_audit_a_permutation import EVIDENCE, LEDGER, MANIFEST_B2, MANIFEST_RV, RCC, REV, ROOT
from run_direction1_cpu_followup import B2_BASE, B2_TUNE, RV_TUNE, TRUCK


README = """# Direction 1 CPU replication

This archive reproduces the manuscript's concentration and allocation audits,
conditional permutations, matched-ESS comparison, temperature sweep, and
validation replay from archived scores, probabilities, logs and predictions.
It verifies the nine truck-rare assignment fits, the 15 B2 Fast-DRO fits,
the ten B2 cross-entropy fits and all 20 derived Spawrious fits. It recomputes WGA from
per-image predictions and pairs within-group contrasts across losses on B2 and Spawrious.
The previous B2 assignment archive remains available for verification.
It contains no model checkpoints or original photographs. The RoadVehicles
manifest contains only the fields required by these audits. Foreground and
background source IDs are opaque identifiers that preserve source equality.

In the extracted directory, with Python 3.10--3.12:

    python -m pip install -r requirements-cpu.txt
    python revision_ot_diagnostics/reproduce_direction1.py

The second command does not need network access, a Git checkout, PyTorch,
or a GPU. It verifies all bundled input hashes, runs the 12 unit tests,
recomputes the CPU evidence and assignment metrics, generates the audit
figures and LaTeX tables, and checks the calibration comparisons.

Outputs:
- revision_ot_diagnostics/evidence/audit_a_permutation: allocation tables,
  permutation summaries and draws, and same_ess_comparison.csv.
- revision_ot_diagnostics/evidence/direction1_optimization: target and
  temperature paths, validation replay, and replayed_table1_accuracy.csv.
- paper_ot_diagnostics/figures: new vector audit figures.
- revision_ot_diagnostics/evidence/abc_retraining: verified arm and paired
  results and group details for truck-rare and the prior B2 assignment audit.
- revision_ot_diagnostics/evidence/b2_replication/p0_p1_comparison: independently
  recomputed B2 Fast-DRO and cross-entropy run metrics and paired contrasts.
- revision_ot_diagnostics/evidence/spawrious_ab contains group accuracy,\n  per-fit metrics and paired contrasts from both allocations.\n- paper_ot_diagnostics/sections contains the assignment and loss tables.

The 252-row ledger provides historical context. The included prediction files
cover the primary tables and audits, rather than all historical ledger entries.
The original calibration table is recomputed from 24 prediction files.
Temperature test values are read from the audited ledger alongside replayed
validation selections. Source compositing and model training are beyond this
CPU report's reproduction scope. Use the accompanying Overleaf ZIP for LaTeX.
"""

REQUIREMENTS = """numpy==1.26.4
pandas==2.3.3
scipy==1.15.3
matplotlib==3.10.9
pyarrow==25.0.1
pytest==9.2.0
"""


def portable_road_manifest():
    columns = ["img_id", "group_id", "y", "split", "class_name", "background_name", "group_role",
               "foreground_source_image_id", "background_source_id"]
    frame = pd.read_parquet(MANIFEST_RV, columns=columns)
    for source in columns[-2:]:
        frame[source] = pd.factorize(frame[source], sort=True)[0]
        assert frame[source].ge(0).all()
    out = BytesIO()
    frame.to_parquet(out, index=False)
    return out.getvalue()


def sources():
    files = {
        LEDGER, RCC, MANIFEST_B2,
        EVIDENCE/"unified_claim_audit.json", EVIDENCE/"p1_manifest_lock.json",
        EVIDENCE/"p1_verified_summary.csv",
        ROOT/"baselines/poter/ot_reweight.py",
        ROOT/"road_vehicles_4x8_poter/specs/reference_group_roles.csv",
        B2_BASE/"b2_ot_scores.npz", B2_BASE/"b2_manifest.csv",
        B2_TUNE/"b2_protocol.json", B2_TUNE/"b2_selection.json",
        B2_TUNE/"temperature_tuning_summary.csv",
        RV_TUNE/"summaries/selected_temperature.json",
        RV_TUNE/"summaries/temperature_tuning_summary.csv",
    }
    files.update(INCOMING/name for name in EXPECTED_ZIP_HASHES)
    files.update(ZIP_HASHES)
    files.update([SPAWRIOUS, REV/"audit_spawrious.py"])
    files.update(REV/name for name in ["reproduce_direction1.py", "run_direction1_cpu_followup.py",
                                      "run_audit_a_permutation.py", "run_p0_rcc_gate2_audit.py",
                                      "make_direction1_paper_figures.py", "audit_abc_experiments.py",
                                      "render_assignment_revision.py", "b2_replication/compare_losses.py"])
    files.update((REV/"tests").glob("test_*.py"))
    for directory in [TRUCK, B2_BASE/"runs", B2_TUNE/"runs", RV_TUNE/"runs"]:
        for name in ["config.json", "val.csv", "validation_complete.json",
                     "sampling_probabilities.csv", "test_predictions.csv"]:
            files.update(directory.glob(f"*/{name}"))
    ledger = pd.read_csv(LEDGER)
    for run in table1_predictions(ledger).itertuples():
        folder = ROOT/run.artifact_path
        path = folder/"test_predictions.csv"
        assert sha256(path.read_bytes()).hexdigest() == run.pred_sha256, path
        files.add(path)
        if run.regime == "NICO++95_FACTS":
            files.add(folder/"config.json")
    return {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in sorted(files)}


def write_checked_zip(path, contents):
    def check_member(name, data):
        if Path(name).suffix in {".tex",".bib",".csv",".json",".md",".py",".txt"}:
            text = data.decode("utf-8-sig", errors="strict")
            assert not check_text_anonymity(text,name), name
            assert not re.search(r"(?i)[a-z]:[\\/]users[\\/]",text), name
        if Path(name).suffix == ".zip":
            with ZipFile(BytesIO(data)) as inner:
                for member in inner.namelist():
                    if not member.endswith("/"):
                        check_member(f"{name}/{member}", inner.read(member))

    for name, data in contents.items():
        check_member(name, data)
    with ZipFile(path,"w",compression=ZIP_DEFLATED) as archive:
        for name,data in contents.items():
            archive.writestr(name,data)
    with ZipFile(path) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(contents)


def main():
    contents = sources()
    contents[MANIFEST_RV.relative_to(ROOT).as_posix()] = portable_road_manifest()
    contents["README.md"] = README.encode()
    contents["requirements-cpu.txt"] = REQUIREMENTS.encode()
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    info = {"source_revision":revision,
            "sha256":{name:sha256(data).hexdigest() for name,data in contents.items()}}
    contents["REPRODUCIBILITY_MANIFEST.json"] = json.dumps(info,indent=2).encode()
    write_checked_zip(REV/"anonymous_artifact_direction1_r6_spawrious.zip",contents)

    paper = ROOT/"paper_ot_diagnostics"
    text_files = sorted((paper/"sections").glob("*.tex"))+[paper/"main.tex",paper/"extended.tex"]
    figures = {name for path in text_files for name in re.findall(
        r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}",path.read_text(encoding="utf-8-sig"))}
    paths = text_files+[paper/name for name in ["llncs.cls","splncs04.bst","references.bib",*sorted(figures)]]
    write_checked_zip(ROOT/"paper_ot_diagnostics_direction1_r6_spawrious_overleaf.zip",
                      {p.relative_to(paper).as_posix():p.read_bytes() for p in paths})


if __name__ == "__main__":
    main()
