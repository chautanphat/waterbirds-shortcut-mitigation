#!/usr/bin/env python
"""Package a self-contained code bundle (.zip) for uploading road_vehicles_4x8_poter to Kaggle.

Includes:
- road_vehicles_4x8_poter/{src,configs,specs,tests,run_pipeline.py,README.md,requirements.txt,NEON_HANDOFF_RoadVehicles_4x8_POTER.md}
- Minimal baselines/poter runtime files needed for Gate 7 (`poter-smoke-test`) inside
  `road_vehicles_4x8_poter/baselines/poter/` so no external POTER repo is needed on Kaggle.
Excludes data/, reports/, __pycache__, .pytest_cache.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

POTER_RUNTIME_FILES = (
    "extract_features.py",
    "ot_reweight.py",
    "models.py",
    "loss.py",
    "utils.py",
    "data/__init__.py",
    "data/confounder_dataset.py",
    "data/dro_dataset.py",
)

INCLUDE_TOP = (
    "README.md",
    "requirements.txt",
    "run_pipeline.py",
    "NEON_HANDOFF_RoadVehicles_4x8_POTER.md",
    "configs",
    "specs",
    "src",
    "tests",
)


def build_kaggle_bundle(output_zip: Path | None = None) -> Path:
    project_root = Path(__file__).resolve().parents[1]
    poter_repo_root = project_root.parent
    out = output_zip or (project_root / "road_vehicles_4x8_kaggle_bundle.zip")

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in INCLUDE_TOP:
            target = project_root / item
            if target.is_file():
                zf.write(target, f"road_vehicles_4x8_poter/{item}")
            elif target.is_dir():
                for f in sorted(target.rglob("*")):
                    if not f.is_file():
                        continue
                    if "__pycache__" in f.parts or ".pytest_cache" in f.parts or f.suffix == ".pyc":
                        continue
                    rel = f.relative_to(project_root).as_posix()
                    zf.write(f, f"road_vehicles_4x8_poter/{rel}")

        poter_dir = poter_repo_root / "baselines" / "poter"
        for rel in POTER_RUNTIME_FILES:
            src_f = poter_dir / rel
            if not src_f.is_file():
                raise FileNotFoundError(f"Missing POTER runtime file: {src_f}")
            zf.write(src_f, f"road_vehicles_4x8_poter/baselines/poter/{rel}")

    return out


if __name__ == "__main__":
    bundle = build_kaggle_bundle()
    print(f"Created Kaggle bundle: {bundle} ({bundle.stat().st_size / 1024:.1f} KB)")
