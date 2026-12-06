"""Tests for Gate 0 inventory, Gate 1 leakage-safe splitting, Stage 1 BG cleaning, and Stage 2 FG matting."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.stage0_inventory import run_inventory
from src.stage0_split import check_leakage, check_reuse_feasibility, run_split_sources
from src.stage1_clean_bg import Detection, run_clean_backgrounds
from src.stage2_matte_fg import compute_ioa, run_matte_foregrounds
from src.utils.config import BACKGROUND_CLASSES, FOREGROUND_CLASSES, load_pipeline_config


def _make_synthetic_image(path: Path, size: Tuple[int, int], seed: int, draw_center_box: bool = False) -> None:
    rng = np.random.default_rng(seed)
    w, h = size
    # Smooth gradient + seeded noise so every image has a distinct pHash unless intentionally duplicated
    yy, xx = np.indices((h, w))
    r = (40 + (xx * 180) // max(1, w) + rng.integers(0, 25, size=(h, w))) % 256
    g = (60 + (yy * 160) // max(1, h) + rng.integers(0, 25, size=(h, w))) % 256
    b = (80 + ((xx + yy) * 90) // max(1, w + h) + rng.integers(0, 25, size=(h, w))) % 256
    arr = np.stack([r, g, b], axis=-1).astype(np.uint8)
    if draw_center_box:
        arr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = [210, 45, 45]
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


def _create_mini_project(tmp_path: Path, n_fg_per_class: int = 12, n_bg_per_cat: int = 12, include_person_cat: bool = True, include_dup: bool = True):
    repo_root = Path(__file__).resolve().parents[1]
    proj = tmp_path / "proj"
    (proj / "configs").mkdir(parents=True)
    (proj / "specs").mkdir(parents=True)
    (proj / "data" / "raw").mkdir(parents=True)

    # Copy pipeline config and tweak fail_if_infeasible=False for mini-pool split tests
    raw_yaml = (repo_root / "configs" / "pipeline.yaml").read_text(encoding="utf-8")
    (proj / "configs" / "pipeline.yaml").write_text(
        raw_yaml.replace("fail_if_infeasible: true", "fail_if_infeasible: false"),
        encoding="utf-8",
    )
    (proj / "configs" / "matrix_c.yaml").write_text(
        (repo_root / "configs" / "matrix_c.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # Build foregrounds.zip (Open Images V7 COCODetectionDataset layout)
    fg_stage = tmp_path / "fg_build"
    images_meta = []
    anns_meta = []
    categories = [{"id": i + 1, "name": c.capitalize()} for i, c in enumerate(FOREGROUND_CLASSES)]
    if include_person_cat:
        categories.append({"id": 99, "name": "Person"})

    img_id = 1
    ann_id = 1
    first_car_path = None
    for y, cls_name in enumerate(FOREGROUND_CLASSES):
        for k in range(n_fg_per_class):
            fname = f"images/{cls_name}_{k:03d}.jpg"
            p = fg_stage / fname
            if include_dup and y == 0 and k == 1 and first_car_path is not None:
                # Exact duplicate of car_000 -> must stay in the SAME split!
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(first_car_path.read_bytes())
            else:
                _make_synthetic_image(p, (256, 256), seed=1000 * (y + 1) + k, draw_center_box=True)
                if y == 0 and k == 0:
                    first_car_path = p
            images_meta.append({"id": img_id, "file_name": fname, "width": 256, "height": 256, "license": 1})
            # Clean central box [64, 64, 128, 128]
            anns_meta.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": y + 1,
                    "bbox": [64.0, 64.0, 128.0, 128.0],
                    "iscrowd": 0,
                    "segmentation": [[64, 64, 192, 64, 192, 192, 64, 192]],  # must be ignored!
                }
            )
            ann_id += 1
            # For one motorcycle image, add an overlapping Person bbox (IoA > 0.02) to verify strict rejection
            if include_person_cat and y == 1 and k == 0:
                anns_meta.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 99,
                        "bbox": [80.0, 50.0, 80.0, 110.0],
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            # For one car image, add a second non-overlapping truck annotation (multi-vehicle source image)
            if y == 0 and k == 2:
                anns_meta.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 3,  # truck
                        "bbox": [10.0, 10.0, 44.0, 44.0],
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            img_id += 1

    coco_payload = {
        "licenses": [{"id": 1, "name": "CC-BY-4.0"}],
        "images": images_meta,
        "annotations": anns_meta,
        "categories": categories,
    }
    (fg_stage / "labels.json").write_text(json.dumps(coco_payload), encoding="utf-8")

    with zipfile.ZipFile(proj / "data" / "raw" / "foregrounds.zip", "w") as zf:
        for f in fg_stage.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(fg_stage).as_posix())

    # Build backgrounds.zip (Places365-derived 8 categories)
    bg_stage = tmp_path / "bg_build"
    first_hw = None
    for b, bg_name in enumerate(BACKGROUND_CLASSES):
        for k in range(n_bg_per_cat):
            p = bg_stage / bg_name / f"{bg_name}_{k:03d}.jpg"
            if include_dup and b == 0 and k == 1 and first_hw is not None:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(first_hw.read_bytes())
            else:
                _make_synthetic_image(p, (256, 256), seed=20000 * (b + 1) + k)
                if b == 0 and k == 0:
                    first_hw = p

    with zipfile.ZipFile(proj / "data" / "raw" / "backgrounds.zip", "w") as zf:
        for f in bg_stage.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(bg_stage).as_posix())

    return proj


class _StubBgDetector:
    detector_name = "stub-YOLO11x"
    detector_version = "test-1.0"

    def detect(self, image_path: Path, min_conf: float = 0.05) -> List[Detection]:
        # Reject every background ending with _000.png as containing a bus above threshold
        if image_path.stem.endswith("_000"):
            return [Detection(class_name="bus", confidence=0.42, bbox_xyxy=(10, 10, 80, 80))]
        return []


class _StubBiRefNet:
    model_version = "stub-BiRefNet-soft-alpha"

    def predict_alpha(self, crop_rgb: np.ndarray) -> np.ndarray:
        h, w = crop_rgb.shape[:2]
        alpha = np.zeros((h, w), dtype=np.float32)
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        ry, rx = max(1.0, h * 0.36), max(1.0, w * 0.36)
        dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
        alpha[dist <= 1.0] = 0.96
        alpha[(dist > 1.0) & (dist <= 1.15)] = 0.45
        return alpha


def test_stage0_inventory_split_clean_and_matte(tmp_path: Path):
    proj = _create_mini_project(tmp_path)
    cfg, root = load_pipeline_config(proj / "configs" / "pipeline.yaml")

    inv = run_inventory(cfg, root, min_disk_gb_fail=0.05)
    assert inv["foreground"]["has_person_annotations"] is True
    assert inv["foreground"]["use_coco_polygon_masks"] is False
    assert inv["foreground"]["polygon_annotations_present_but_ignored"] > 0
    assert inv["foreground"]["multi_vehicle_source_images"] >= 1
    assert set(inv["background"]["counts_per_category"].keys()) == set(BACKGROUND_CLASSES)

    split_summary = run_split_sources(cfg, root)
    assert split_summary["leakage_check"]["passed"] is True
    assert split_summary["foreground"]["clusters_with_duplicates"] >= 1
    assert split_summary["background"]["clusters_with_duplicates"] >= 1

    # Verify duplicate car_000 and car_001 landed in the exact SAME split
    fg_sp = pd.read_parquet(root / "data" / "work" / "splits" / "foreground_splits.parquet")
    s0 = set(fg_sp.loc[fg_sp["source_image_id"].isin(["car_000", "car_001"]), "split_name"])
    assert len(s0) == 1
    # Multi-vehicle source image car_002 (has car + truck) must stay in ONE split
    s_multi = set(fg_sp.loc[fg_sp["source_image_id"] == "car_002", "split_name"])
    assert len(s_multi) == 1
    # Verify feasibility accurately detects shortage on tiny 12-item pool
    assert split_summary["reuse_feasibility"]["feasible"] is False
    assert len(split_summary["reuse_feasibility"]["shortages"]) > 0

    # Stage 1 background cleaning rejects bus detections and produces placement records + 8 contact sheets
    bg_qc = run_clean_backgrounds(cfg, root, detector=_StubBgDetector())
    assert bg_qc["rejected"] == len(BACKGROUND_CLASSES)  # one _000 per category
    assert bg_qc["accepted"] == 12 * len(BACKGROUND_CLASSES) - len(BACKGROUND_CLASSES)
    assert len(bg_qc["contact_sheets"]) == 8

    # Stage 2 foreground matting rejects the person-overlapping motorcycle (IoA > 0.02) and ignores polygons
    fg_qc = run_matte_foregrounds(cfg, root, matte_predictor=_StubBiRefNet())
    assert fg_qc["use_coco_polygon_masks"] is False
    assert fg_qc["person_check_method"] == "coco_person_annotations"
    qc_df = pd.read_csv(root / "reports" / "foreground_qc_report.csv")
    moto0 = qc_df[qc_df["source_image_id"] == "motorcycle_000"].iloc[0]
    assert moto0["decision"] == "rejected"
    assert "person_overlap_ioa" in str(moto0["rejection_reason"])
    assert fg_qc["accepted"] > 0


def test_missing_background_category_refused_without_silent_substitution(tmp_path: Path):
    proj = _create_mini_project(tmp_path, n_fg_per_class=2, n_bg_per_cat=2)
    # Remove desert_road from backgrounds.zip
    bg_zip = proj / "data" / "raw" / "backgrounds.zip"
    tmp_zip = tmp_path / "bg_no_desert.zip"
    with zipfile.ZipFile(bg_zip, "r") as zin, zipfile.ZipFile(tmp_zip, "w") as zout:
        for info in zin.infolist():
            if not info.filename.startswith("desert_road/"):
                zout.writestr(info, zin.read(info.filename))
    tmp_zip.replace(bg_zip)

    cfg, root = load_pipeline_config(proj / "configs" / "pipeline.yaml")
    with pytest.raises(ValueError, match="desert_road"):
        run_inventory(cfg, root, force=True, min_disk_gb_fail=0.05)


def test_missing_person_annotations_refused_when_no_detector(tmp_path: Path, monkeypatch):
    import src.stage2_matte_fg as s2

    def _no_yolo(*args, **kwargs):
        raise ImportError("ultralytics unavailable in simulated no-detector test")

    monkeypatch.setattr(s2, "YOLOPersonFallbackDetector", _no_yolo)
    proj = _create_mini_project(tmp_path, n_fg_per_class=3, n_bg_per_cat=3, include_person_cat=False)
    cfg, root = load_pipeline_config(proj / "configs" / "pipeline.yaml")
    inv = run_inventory(cfg, root, min_disk_gb_fail=0.05)
    assert inv["foreground"]["has_person_annotations"] is False
    run_split_sources(cfg, root)
    with pytest.raises(RuntimeError, match="does NOT contain Person annotations"):
        run_matte_foregrounds(cfg, root, matte_predictor=_StubBiRefNet(), person_detector=None)


def test_ioa_helper():
    assert compute_ioa((0, 0, 100, 100), (90, 90, 120, 120)) == pytest.approx(0.01)
    assert compute_ioa((0, 0, 100, 100), (80, 80, 120, 120)) == pytest.approx(0.04)
