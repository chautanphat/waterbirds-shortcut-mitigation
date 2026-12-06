"""Stage 0 — Preflight, archive integrity verification, and source inventory (Gate 0).

Inspects actual archive contents without assuming directory structure:
- Computes SHA-256 of foregrounds.zip and backgrounds.zip.
- Checks available disk space and Python/model runtime dependencies.
- Extracts archives resumably into data/extracted/{foregrounds,backgrounds}/.
- Parses Open Images V7 COCODetectionDataset export:
  * verifies all 4 foreground classes (car, motorcycle, truck, bicycle);
  * records whether Person annotations are present;
  * normalizes annotations to canonical schema with stable foreground_instance_id;
  * detects multi-vehicle source images and runs complete image decode/integrity scan.
- Parses Places365-derived background archive:
  * verifies all 8 requested background categories without silent substitution;
  * records explicit mapping from archive folders to canonical categories;
  * runs complete image decode/integrity scan.
- Writes:
  * reports/preflight_report.json
  * reports/archive_integrity.json
  * reports/source_inventory.json
  * reports/source_counts_by_class.csv
  * reports/background_category_mapping.csv
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
from PIL import Image

from .utils.config import (
    BACKGROUND_CLASSES,
    BACKGROUND_TO_ID,
    FOREGROUND_CLASSES,
    FOREGROUND_TO_ID,
    CheckpointManager,
    hardware_summary,
    record_run_event,
    resolve_path,
    utc_now_iso,
    write_csv,
    write_json,
)
from .utils.hashing import sha256_file
from .utils.matrix_c import MatrixCValidationError, load_and_validate_matrix_c

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Canonical synonyms for Open Images V7 COCO category matching (case-insensitive).
# We do NOT silently map unrelated categories.
_FG_ALIASES: Dict[str, str] = {
    "car": "car",
    "motorcycle": "motorcycle",
    "truck": "truck",
    "bicycle": "bicycle",
}

_PERSON_LABELS = {"person", "man", "woman", "boy", "girl", "human body"}

# Exact folder-name normalization for Places365-derived background archives.
# Note: desert_road is NOT silently substituted with desert/sand or any other scene.
_BG_EXACT_NAMES: Dict[str, str] = {name: name for name in BACKGROUND_CLASSES}


def _normalize_token(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _check_optional_packages() -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for pkg in (
        "torch",
        "torchvision",
        "PIL",
        "cv2",
        "numpy",
        "pandas",
        "pyarrow",
        "yaml",
        "scipy",
        "sklearn",
        "ultralytics",
        "transformers",
        "timm",
        "onnxruntime",
    ):
        try:
            mod = __import__(pkg)
            results[pkg] = {"installed": True, "version": getattr(mod, "__version__", "unknown")}
        except Exception:
            results[pkg] = {"installed": False, "version": None}
    return results


def run_preflight(
    cfg: Mapping[str, Any],
    project_root: Path,
    min_disk_gb_warn: float = 20.0,
    min_disk_gb_fail: float = 5.0,
) -> Dict[str, Any]:
    """Run non-destructive preflight checks for Gate 0 & Gate 4 readiness."""
    t0 = time.perf_counter()
    fg_archive = resolve_path(project_root, cfg["sources"]["foreground"]["archive"])
    bg_archive = resolve_path(project_root, cfg["sources"]["background"]["archive"])
    matrix_path = resolve_path(project_root, cfg["matrix_c"]["file"])
    roles_csv_path = project_root / "specs" / "reference_group_roles.csv"

    disk = shutil.disk_usage(project_root)
    free_gb = round(disk.free / 1e9, 2)
    total_gb = round(disk.total / 1e9, 2)

    fg_info: Dict[str, Any] = {
        "path": str(fg_archive),
        "exists": fg_archive.is_file(),
        "size_bytes": fg_archive.stat().st_size if fg_archive.is_file() else None,
        "sha256": sha256_file(fg_archive) if fg_archive.is_file() else None,
        "zip_valid": zipfile.is_zipfile(fg_archive) if fg_archive.is_file() else False,
    }
    bg_info: Dict[str, Any] = {
        "path": str(bg_archive),
        "exists": bg_archive.is_file(),
        "size_bytes": bg_archive.stat().st_size if bg_archive.is_file() else None,
        "sha256": sha256_file(bg_archive) if bg_archive.is_file() else None,
        "zip_valid": zipfile.is_zipfile(bg_archive) if bg_archive.is_file() else False,
    }

    matrix_status: Dict[str, Any] = {"path": str(matrix_path), "valid": False, "error": None}
    try:
        res = load_and_validate_matrix_c(matrix_path, roles_csv_path=roles_csv_path)
        matrix_status["valid"] = True
        matrix_status["floor_clamped_cells"] = res.floor_clamped_cells
    except (MatrixCValidationError, FileNotFoundError) as exc:
        matrix_status["error"] = str(exc)

    packages = _check_optional_packages()
    blockers: List[str] = []
    warnings_list: List[str] = []

    if not fg_info["exists"]:
        blockers.append(
            f"Missing foreground archive: {fg_archive} "
            "(user Drive folder ID: 1pvImdtpPvSuCsHPrQvt1yrosRmv8N9gH)"
        )
    elif not fg_info["zip_valid"]:
        blockers.append(f"Foreground archive is not a valid zip file: {fg_archive}")

    if not bg_info["exists"]:
        blockers.append(
            f"Missing background archive: {bg_archive} "
            "(user Drive folder ID: 1pvImdtpPvSuCsHPrQvt1yrosRmv8N9gH)"
        )
    elif not bg_info["zip_valid"]:
        blockers.append(f"Background archive is not a valid zip file: {bg_archive}")

    if free_gb < min_disk_gb_fail:
        blockers.append(
            f"Insufficient free disk space: {free_gb} GB free (minimum {min_disk_gb_fail} GB required)."
        )
    elif free_gb < min_disk_gb_warn:
        warnings_list.append(
            f"Low free disk space: {free_gb} GB free (recommended >= {min_disk_gb_warn} GB for full 12k build)."
        )

    if not packages["ultralytics"]["installed"]:
        warnings_list.append("Package 'ultralytics' not installed (required for Stage 1 YOLO11x/YOLOv8x background cleaning).")
    if not (packages["timm"]["installed"] or packages["onnxruntime"]["installed"]):
        warnings_list.append(
            "Neither 'timm' (for HuggingFace BiRefNet) nor 'onnxruntime' (for ONNX BiRefNet) is installed for Stage 2."
        )
    if not matrix_status["valid"]:
        warnings_list.append(f"Gate 4 pending (Matrix C / group roles not yet filled): {matrix_status['error']}")

    report = {
        "timestamp_utc": utc_now_iso(),
        "project_root": str(project_root),
        "gate0_ready": len(blockers) == 0,
        "gate4_matrix_c_ready": matrix_status["valid"],
        "blockers": blockers,
        "warnings": warnings_list,
        "disk": {"total_gb": total_gb, "free_gb": free_gb, "warn_gb": min_disk_gb_warn, "fail_gb": min_disk_gb_fail},
        "archives": {"foreground": fg_info, "background": bg_info},
        "matrix_c": matrix_status,
        "packages": packages,
        "hardware": hardware_summary(),
    }

    write_json(project_root / "reports" / "preflight_report.json", report)
    record_run_event(
        project_root,
        stage="preflight",
        status="ok" if report["gate0_ready"] else "blocked",
        seed=int(cfg["dataset"]["seed"]),
        runtime_sec=time.perf_counter() - t0,
        details={"gate0_ready": report["gate0_ready"], "blockers": blockers, "warnings": warnings_list},
    )
    return report


def _safe_extract_zip(archive_path: Path, dest_dir: Path, expected_sha256: str) -> Dict[str, Any]:
    marker = dest_dir / ".extract_complete.json"
    if marker.is_file():
        prev = json.loads(marker.read_text(encoding="utf-8"))
        if prev.get("archive_sha256") == expected_sha256:
            return {"status": "reused", "member_count": prev.get("member_count", 0)}

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    dest_resolved = dest_dir.resolve()
    member_count = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            target = (dest_dir / info.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe zip member path traversal detected: {info.filename}")
            zf.extract(info, dest_dir)
            if not info.is_dir():
                member_count += 1

    write_json(
        marker,
        {
            "archive_path": str(archive_path),
            "archive_sha256": expected_sha256,
            "member_count": member_count,
            "extracted_at_utc": utc_now_iso(),
        },
    )
    return {"status": "extracted", "member_count": member_count}


def _scan_image_integrity(path: Path) -> Tuple[bool, Optional[int], Optional[int], Optional[str], Optional[str]]:
    try:
        with Image.open(path) as im:
            im.load()
            w, h = im.size
            mode = im.mode
        if w <= 0 or h <= 0:
            return False, None, None, None, "non_positive_dimensions"
        return True, int(w), int(h), str(mode), None
    except Exception as exc:
        return False, None, None, None, f"{type(exc).__name__}: {exc}"


def _find_coco_json_files(fg_dir: Path) -> List[Path]:
    candidates: List[Path] = []
    for p in sorted(fg_dir.rglob("*.json")):
        if p.name.startswith("."):
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                head = json.load(f)
            if isinstance(head, dict) and {"images", "annotations", "categories"}.issubset(head.keys()):
                candidates.append(p)
        except Exception:
            continue
    return candidates


def _resolve_coco_image_path(fg_dir: Path, coco_json_dir: Path, file_name: str, by_basename: Mapping[str, List[Path]]) -> Optional[Path]:
    rel = Path(file_name)
    for base in (coco_json_dir, coco_json_dir / "data", coco_json_dir / "images", fg_dir, fg_dir / "data", fg_dir / "images"):
        cand = base / rel
        if cand.is_file():
            return cand
    matches = by_basename.get(rel.name, [])
    if len(matches) == 1:
        return matches[0]
    return None


def _inspect_foregrounds(fg_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    coco_files = _find_coco_json_files(fg_dir)
    if not coco_files:
        raise ValueError(
            f"No COCODetectionDataset JSON annotation file (with images/annotations/categories) "
            f"found in {fg_dir}."
        )

    # Index all image files in fg_dir for fallback resolution
    by_basename: Dict[str, List[Path]] = {}
    all_image_files: List[Path] = []
    for p in sorted(fg_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            all_image_files.append(p)
            by_basename.setdefault(p.name, []).append(p)

    fg_rows: List[Dict[str, Any]] = []
    other_rows: List[Dict[str, Any]] = []
    unreadable_files: List[Dict[str, Any]] = []
    verified_images: Dict[str, Dict[str, Any]] = {}
    discovered_categories: Dict[str, int] = {}
    has_person_annotations = False
    person_category_names: List[str] = []
    polygon_annotations_detected = 0

    for coco_path in coco_files:
        data = json.loads(coco_path.read_text(encoding="utf-8"))
        licenses = {
            int(lic["id"]): str(lic.get("name") or lic.get("url") or lic["id"])
            for lic in data.get("licenses", [])
            if "id" in lic
        }
        cat_id_to_name: Dict[int, str] = {}
        for cat in data.get("categories", []):
            cid = int(cat["id"])
            cname = str(cat["name"])
            cat_id_to_name[cid] = cname
            discovered_categories[cname] = discovered_categories.get(cname, 0)
            norm = _normalize_token(cname)
            if norm in _PERSON_LABELS:
                has_person_annotations = True
                if cname not in person_category_names:
                    person_category_names.append(cname)

        img_by_id: Dict[Any, Dict[str, Any]] = {}
        for img_entry in data.get("images", []):
            img_by_id[img_entry["id"]] = img_entry

        for ann in data.get("annotations", []):
            cid = int(ann["category_id"])
            raw_cname = cat_id_to_name.get(cid, str(cid))
            norm_cname = _normalize_token(raw_cname)
            discovered_categories[raw_cname] = discovered_categories.get(raw_cname, 0) + 1

            seg = ann.get("segmentation")
            if seg:
                polygon_annotations_detected += 1

            img_entry = img_by_id.get(ann["image_id"])
            if img_entry is None:
                continue
            file_name = str(img_entry["file_name"])
            source_image_id = str(img_entry.get("open_images_id") or Path(file_name).stem or img_entry["id"])

            if source_image_id not in verified_images:
                resolved = _resolve_coco_image_path(fg_dir, coco_path.parent, file_name, by_basename)
                if resolved is None:
                    unreadable_files.append(
                        {"source_image_id": source_image_id, "file_name": file_name, "error": "file_not_found"}
                    )
                    verified_images[source_image_id] = {"ok": False}
                else:
                    ok, w, h, mode, err = _scan_image_integrity(resolved)
                    if not ok:
                        unreadable_files.append(
                            {"source_image_id": source_image_id, "file_name": str(resolved), "error": err}
                        )
                        verified_images[source_image_id] = {"ok": False}
                    else:
                        verified_images[source_image_id] = {
                            "ok": True,
                            "image_path": str(resolved.resolve()),
                            "rel_path": resolved.relative_to(fg_dir).as_posix(),
                            "width": w,
                            "height": h,
                            "color_mode": mode,
                            "license": licenses.get(
                                int(img_entry["license"]), str(img_entry.get("license", "unknown"))
                            )
                            if img_entry.get("license") is not None
                            else str(img_entry.get("license_url") or "unknown"),
                        }

            img_meta = verified_images[source_image_id]
            if not img_meta.get("ok"):
                continue

            bbox = ann.get("bbox", [0, 0, 0, 0])
            ann_id = str(ann["id"])
            instance_id = f"{source_image_id}__{ann_id}"
            record = {
                "source_image_id": source_image_id,
                "annotation_id": ann_id,
                "foreground_instance_id": instance_id,
                "raw_category_name": raw_cname,
                "bbox": [float(v) for v in bbox[:4]],
                "image_path": img_meta["image_path"],
                "rel_path": img_meta["rel_path"],
                "width": int(img_meta["width"]),
                "height": int(img_meta["height"]),
                "color_mode": img_meta["color_mode"],
                "license": img_meta["license"],
                "is_truncated": int(ann.get("is_truncated", ann.get("IsTruncated", 0)) or 0),
                "is_occluded": int(ann.get("is_occluded", ann.get("IsOccluded", 0)) or 0),
                "is_group_of": int(ann.get("is_group_of", ann.get("IsGroupOf", 0)) or 0),
                "iscrowd": int(ann.get("iscrowd", 0) or 0),
            }

            if norm_cname in _FG_ALIASES:
                canonical = _FG_ALIASES[norm_cname]
                record["class_name"] = canonical
                record["y"] = FOREGROUND_TO_ID[canonical]
                fg_rows.append(record)
            elif norm_cname in _PERSON_LABELS or norm_cname in {"bus", "van", "train", "vehicle"}:
                record["aux_role"] = "person" if norm_cname in _PERSON_LABELS else "other_vehicle"
                other_rows.append(record)

    fg_df = pd.DataFrame(fg_rows)
    other_df = pd.DataFrame(other_rows)

    present_classes = set(fg_df["class_name"].unique().tolist()) if not fg_df.empty else set()
    missing_classes = [c for c in FOREGROUND_CLASSES if c not in present_classes]
    if missing_classes:
        raise ValueError(
            f"Gate 0 failed: missing required foreground class(es) in Open Images export: {missing_classes}. "
            f"Discovered categories: {sorted(discovered_categories.keys())}"
        )

    # Mark multi-vehicle source images
    inst_per_img = fg_df.groupby("source_image_id")["foreground_instance_id"].transform("count")
    fg_df["num_target_vehicles_in_image"] = inst_per_img.astype(int)
    fg_df["multi_vehicle_image"] = fg_df["num_target_vehicles_in_image"] > 1

    summary = {
        "coco_annotation_files": [str(p.relative_to(fg_dir).as_posix()) for p in coco_files],
        "total_archive_image_files": len(all_image_files),
        "valid_annotated_source_images": int(fg_df["source_image_id"].nunique()),
        "total_target_instances": int(len(fg_df)),
        "multi_vehicle_source_images": int(
            fg_df.loc[fg_df["multi_vehicle_image"], "source_image_id"].nunique()
        ),
        "has_person_annotations": bool(has_person_annotations),
        "person_category_names": person_category_names,
        "aux_annotations_count": int(len(other_df)),
        "polygon_annotations_present_but_ignored": int(polygon_annotations_detected),
        "use_coco_polygon_masks": False,
        "discovered_categories": discovered_categories,
        "instances_per_class": {
            c: int((fg_df["class_name"] == c).sum()) for c in FOREGROUND_CLASSES
        },
        "unique_source_images_per_class": {
            c: int(fg_df.loc[fg_df["class_name"] == c, "source_image_id"].nunique())
            for c in FOREGROUND_CLASSES
        },
        "unreadable_or_missing_files_count": len(unreadable_files),
        "unreadable_or_missing_files_sample": unreadable_files[:25],
    }
    return fg_df, other_df, summary


def _inspect_backgrounds(
    bg_dir: Path,
    explicit_mapping: Optional[Mapping[str, str]] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, Any]]:
    """Inspect Places365-derived background archive without silent category substitution."""
    # Optional mapping JSON inside archive (e.g., category_mapping.json)
    archive_map: Dict[str, str] = {}
    for map_name in ("category_mapping.json", "background_category_mapping.json"):
        cand = next(iter(sorted(bg_dir.rglob(map_name))), None)
        if cand is not None:
            raw_map = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(raw_map, dict):
                archive_map.update({str(k): str(v) for k, v in raw_map.items()})
    if explicit_mapping:
        archive_map.update({str(k): str(v) for k, v in explicit_mapping.items()})

    # Find all image files and determine their parent category folder
    image_files = [
        p for p in sorted(bg_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_files:
        raise ValueError(f"No image files found in background archive directory: {bg_dir}")

    folder_to_files: Dict[str, List[Path]] = {}
    for p in image_files:
        rel = p.relative_to(bg_dir)
        # Category is the immediate parent folder name (e.g. highway/0001.jpg or h/highway/0001.jpg)
        folder_key = rel.parent.as_posix()
        folder_to_files.setdefault(folder_key, []).append(p)

    mapping_rows: List[Dict[str, Any]] = []
    ambiguous_folders: List[str] = []
    unmapped_folders: List[str] = []
    bg_rows: List[Dict[str, Any]] = []
    unreadable_files: List[Dict[str, Any]] = []
    resolutions: Dict[str, int] = {}
    color_modes: Dict[str, int] = {}

    for folder_key, files in sorted(folder_to_files.items()):
        leaf = Path(folder_key).name if folder_key != "." else ""
        norm_leaf = _normalize_token(leaf)
        norm_full = _normalize_token(folder_key)

        mapped: Optional[str] = None
        mapping_source = "unmapped"
        if folder_key in archive_map:
            mapped = _normalize_token(archive_map[folder_key])
            mapping_source = "explicit_mapping"
        elif leaf in archive_map:
            mapped = _normalize_token(archive_map[leaf])
            mapping_source = "explicit_mapping"
        elif norm_leaf in _BG_EXACT_NAMES:
            mapped = _BG_EXACT_NAMES[norm_leaf]
            mapping_source = "exact_folder_name"
        elif norm_full in _BG_EXACT_NAMES:
            mapped = _BG_EXACT_NAMES[norm_full]
            mapping_source = "exact_folder_name"

        if mapped is not None and mapped not in BACKGROUND_TO_ID:
            ambiguous_folders.append(f"{folder_key} -> {mapped}")
            mapped = None

        mapping_rows.append(
            {
                "archive_folder": folder_key,
                "leaf_folder": leaf,
                "mapped_category": mapped or "",
                "place_id": BACKGROUND_TO_ID[mapped] if mapped else "",
                "mapping_source": mapping_source,
                "raw_file_count": len(files),
            }
        )
        if mapped is None:
            unmapped_folders.append(folder_key)
            continue

        place_id = BACKGROUND_TO_ID[mapped]
        for fpath in files:
            rel_posix = fpath.relative_to(bg_dir).as_posix()
            ok, w, h, mode, err = _scan_image_integrity(fpath)
            if not ok:
                unreadable_files.append({"rel_path": rel_posix, "category": mapped, "error": err})
                continue
            res_key = f"{w}x{h}"
            resolutions[res_key] = resolutions.get(res_key, 0) + 1
            color_modes[str(mode)] = color_modes.get(str(mode), 0) + 1
            bg_rows.append(
                {
                    "background_source_id": rel_posix,
                    "place_filename": f"/{rel_posix}",
                    "background_name": mapped,
                    "place": place_id,
                    "archive_folder": folder_key,
                    "image_path": str(fpath.resolve()),
                    "width": int(w),
                    "height": int(h),
                    "color_mode": str(mode),
                }
            )

    bg_df = pd.DataFrame(bg_rows)
    present_cats = set(bg_df["background_name"].unique().tolist()) if not bg_df.empty else set()
    missing_cats = [c for c in BACKGROUND_CLASSES if c not in present_cats]

    if ambiguous_folders:
        raise ValueError(
            f"Gate 0 failed: ambiguous background category mappings: {ambiguous_folders}. "
            "Do not silently substitute categories."
        )
    if missing_cats:
        raise ValueError(
            f"Gate 0 failed: missing required background category(ies): {missing_cats}. "
            f"Unmapped folders in archive: {unmapped_folders}. "
            "Do not silently substitute desert_road or any other scene."
        )

    summary = {
        "total_archive_image_files": len(image_files),
        "valid_mapped_backgrounds": int(len(bg_df)),
        "counts_per_category": {
            c: int((bg_df["background_name"] == c).sum()) for c in BACKGROUND_CLASSES
        },
        "resolutions": resolutions,
        "color_modes": color_modes,
        "unmapped_folders": unmapped_folders,
        "unreadable_files_count": len(unreadable_files),
        "unreadable_files_sample": unreadable_files[:25],
    }
    return bg_df, mapping_rows, summary


def run_inventory(
    cfg: Mapping[str, Any],
    project_root: Path,
    force: bool = False,
    min_disk_gb_fail: float = 5.0,
) -> Dict[str, Any]:
    """Run Gate 0 archive integrity check, extraction, and full source inventory."""
    t0 = time.perf_counter()
    preflight = run_preflight(cfg, project_root, min_disk_gb_fail=min_disk_gb_fail)
    if not preflight["gate0_ready"]:
        raise RuntimeError(
            "Gate 0 preflight failed; cannot run inventory. Blockers:\n- "
            + "\n- ".join(preflight["blockers"])
        )

    fg_archive = resolve_path(project_root, cfg["sources"]["foreground"]["archive"])
    bg_archive = resolve_path(project_root, cfg["sources"]["background"]["archive"])
    fg_sha = preflight["archives"]["foreground"]["sha256"]
    bg_sha = preflight["archives"]["background"]["sha256"]
    fingerprint = f"fg:{fg_sha}|bg:{bg_sha}"

    ckpt = CheckpointManager(project_root)
    fg_out_parquet = project_root / "data" / "work" / "deduplicated" / "foreground_inventory.parquet"
    other_out_parquet = project_root / "data" / "work" / "deduplicated" / "foreground_aux_annotations.parquet"
    bg_out_parquet = project_root / "data" / "work" / "deduplicated" / "background_inventory.parquet"

    if (
        not force
        and ckpt.is_done("stage0_inventory", fingerprint=fingerprint)
        and fg_out_parquet.is_file()
        and bg_out_parquet.is_file()
    ):
        return json.loads((project_root / "reports" / "source_inventory.json").read_text(encoding="utf-8"))

    fg_extract_dir = project_root / "data" / "extracted" / "foregrounds"
    bg_extract_dir = project_root / "data" / "extracted" / "backgrounds"

    fg_extract_info = _safe_extract_zip(fg_archive, fg_extract_dir, fg_sha)
    bg_extract_info = _safe_extract_zip(bg_archive, bg_extract_dir, bg_sha)

    fg_df, other_df, fg_summary = _inspect_foregrounds(fg_extract_dir)
    explicit_bg_map = cfg.get("sources", {}).get("background", {}).get("category_mapping")
    bg_df, bg_mapping_rows, bg_summary = _inspect_backgrounds(bg_extract_dir, explicit_mapping=explicit_bg_map)

    fg_out_parquet.parent.mkdir(parents=True, exist_ok=True)
    fg_df.to_parquet(fg_out_parquet, index=False)
    other_df.to_parquet(other_out_parquet, index=False)
    bg_df.to_parquet(bg_out_parquet, index=False)

    archive_integrity = {
        "timestamp_utc": utc_now_iso(),
        "disk": preflight["disk"],
        "foreground_archive": {**preflight["archives"]["foreground"], "extract": fg_extract_info},
        "background_archive": {**preflight["archives"]["background"], "extract": bg_extract_info},
        "foreground_unreadable_count": fg_summary["unreadable_or_missing_files_count"],
        "background_unreadable_count": bg_summary["unreadable_files_count"],
        "gate0_passed": True,
    }
    source_inventory = {
        "timestamp_utc": utc_now_iso(),
        "fingerprint": fingerprint,
        "foreground": fg_summary,
        "background": bg_summary,
    }

    counts_rows: List[Dict[str, Any]] = []
    for y, c in enumerate(FOREGROUND_CLASSES):
        counts_rows.append(
            {
                "pool": "foreground",
                "class_id": y,
                "class_name": c,
                "instance_count": fg_summary["instances_per_class"][c],
                "unique_source_image_count": fg_summary["unique_source_images_per_class"][c],
            }
        )
    for b, c in enumerate(BACKGROUND_CLASSES):
        counts_rows.append(
            {
                "pool": "background",
                "class_id": b,
                "class_name": c,
                "instance_count": bg_summary["counts_per_category"][c],
                "unique_source_image_count": bg_summary["counts_per_category"][c],
            }
        )

    write_json(project_root / "reports" / "archive_integrity.json", archive_integrity)
    write_json(project_root / "reports" / "source_inventory.json", source_inventory)
    write_csv(project_root / "reports" / "source_counts_by_class.csv", counts_rows)
    write_csv(project_root / "reports" / "background_category_mapping.csv", bg_mapping_rows)

    ckpt.save(
        "stage0_inventory",
        {
            "status": "completed",
            "fingerprint": fingerprint,
            "foreground_instances": len(fg_df),
            "background_images": len(bg_df),
        },
    )
    record_run_event(
        project_root,
        stage="inventory",
        status="completed",
        seed=int(cfg["dataset"]["seed"]),
        runtime_sec=time.perf_counter() - t0,
        details={
            "fg_instances": len(fg_df),
            "fg_unique_images": fg_summary["valid_annotated_source_images"],
            "bg_images": len(bg_df),
            "has_person_annotations": fg_summary["has_person_annotations"],
        },
    )
    return source_inventory
