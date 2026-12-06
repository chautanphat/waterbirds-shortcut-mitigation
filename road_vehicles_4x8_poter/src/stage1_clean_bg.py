"""Stage 1 — Background cleaning (YOLO11x / YOLOv8x) and per-background placement records.

Specification rules (Sections 7 and 9.3):
- Configurable YOLO11x (with YOLOv8x fallback) detecting and rejecting:
  {car, motorcycle, bus, truck, bicycle} at initial confidence threshold 0.15.
- Record detector name/version, confidence threshold, detected boxes/classes/confidences,
  decision (accepted, rejected, needs_review), and rejection reason.
- Normalize or reject unexpected resolutions with ONE documented rule:
  expected 256x256; do NOT upscale to 512x512; if an input is larger than 256x256,
  deterministic center-crop-square + Lanczos downscale to 256x256; if strictly smaller
  than 256x256, reject (no upscaling).
- Compute per-background ground/support region & placement anchor (NO global fixed pad_y).
- Generate contact sheets for all 8 categories (>= 50 candidates/category when available)
  for manual human review.
- Resumable via incremental checkpointing keyed by background_source_id.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .utils.config import (
    BACKGROUND_CLASSES,
    EXPECTED_OUTPUT_HEIGHT,
    EXPECTED_OUTPUT_WIDTH,
    CheckpointManager,
    record_run_event,
    utc_now_iso,
    write_csv,
    write_json,
)
from .utils.contact_sheets import build_grid_contact_sheet

DEFAULT_REJECT_CLASSES = ("car", "motorcycle", "bus", "truck", "bicycle")
# Standard COCO class IDs for Ultralytics YOLO models
COCO_VEHICLE_NAME_MAP = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]


class BackgroundVehicleDetector:
    """Wrapper around Ultralytics YOLO11x with YOLOv8x fallback."""

    def __init__(
        self,
        primary_model: str = "YOLO11x",
        fallback_model: str = "YOLOv8x",
        device: Optional[str] = None,
    ):
        try:
            import ultralytics
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Stage 1 requires 'ultralytics' for YOLO11x/YOLOv8x background cleaning. "
                "Install with: pip install ultralytics"
            ) from exc

        weight_map = {
            "YOLO11x": "yolo11x.pt",
            "YOLOv8x": "yolov8x.pt",
        }
        chosen_name = primary_model
        try:
            self.model = YOLO(weight_map.get(primary_model, primary_model))
        except Exception:
            chosen_name = fallback_model
            self.model = YOLO(weight_map.get(fallback_model, fallback_model))

        self.detector_name = chosen_name
        self.detector_version = f"ultralytics-{getattr(ultralytics, '__version__', 'unknown')}"
        self.device = device

    def _parse_result(self, res) -> List[Detection]:
        dets: List[Detection] = []
        if res.boxes is None:
            return dets
        cls_ids = res.boxes.cls.cpu().numpy().astype(int).tolist()
        confs = res.boxes.conf.cpu().numpy().astype(float).tolist()
        xyxys = res.boxes.xyxy.cpu().numpy().astype(float).tolist()
        names = getattr(res, "names", {}) or {}
        for cid, conf, box in zip(cls_ids, confs, xyxys):
            cname = str(names.get(cid, COCO_VEHICLE_NAME_MAP.get(cid, str(cid)))).lower()
            dets.append(
                Detection(
                    class_name=cname,
                    confidence=float(conf),
                    bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )
        return dets

    def detect(self, image_path: Path, min_conf: float = 0.05) -> List[Detection]:
        return self.detect_batch([image_path], min_conf=min_conf)[0]

    def detect_batch(self, image_paths: Sequence[Path], min_conf: float = 0.05) -> List[List[Detection]]:
        import torch

        if not image_paths:
            return []
        kwargs: Dict[str, Any] = {
            "conf": min_conf,
            "verbose": False,
            "half": bool(torch.cuda.is_available()),
        }
        if self.device is not None:
            kwargs["device"] = self.device
        results = self.model.predict([str(p) for p in image_paths], **kwargs)
        return [self._parse_result(res) for res in results]


def normalize_background_image(
    src_path: Path,
    dest_path: Path,
    target_w: int = EXPECTED_OUTPUT_WIDTH,
    target_h: int = EXPECTED_OUTPUT_HEIGHT,
    reuse_native_in_place: bool = True,
) -> Tuple[bool, str, Tuple[int, int], Path]:
    """Apply ONE documented resolution rule:
    - Exact 256x256 RGB -> reuse directly in place (avoids duplicating 40k PNGs on disk)
      or save PNG if reuse_native_in_place=False.
    - Larger than 256x256 -> center-crop square + Lanczos downscale to 256x256 (never upscale).
    - Smaller than 256 in either dimension -> reject (do not upscale).
    """
    with Image.open(src_path) as im:
        w, h = im.size
        mode = im.mode
        if w < target_w or h < target_h:
            return False, f"resolution_below_{target_w}x{target_h}:{w}x{h}", (w, h), src_path
        if w == target_w and h == target_h and mode == "RGB" and reuse_native_in_place:
            return True, "native_256x256", (w, h), src_path.resolve()
        im_rgb = im.convert("RGB")
        if w == target_w and h == target_h:
            rule = "native_256x256_rgb_converted"
            out = im_rgb
        else:
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            out = im_rgb.crop((left, top, left + side, top + side)).resize(
                (target_w, target_h), Image.Resampling.LANCZOS
            )
            rule = f"center_square_downscale_from_{w}x{h}"
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        out.save(dest_path, format="PNG")
    return True, rule, (w, h), dest_path.resolve()


def estimate_ground_placement_record(image_rgb: np.ndarray) -> Dict[str, Any]:
    """Estimate background-specific ground/support region and contact anchor (NO global pad_y).

    Uses per-image edge/gradient horizon estimation and lower-plane texture smoothness
    to propose:
    - horizon_y (normalized and pixel)
    - support_polygon (4-corner trapezoid on the ground plane)
    - ground_anchor_xy (wheel/tire ground-contact anchor x, y in pixels)
    - confidence score in [0, 1]
    """
    h, w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    edge_mag = np.sqrt(grad_x**2 + grad_y**2)

    # Estimate horizon row in [0.22*h, 0.58*h] where horizontal edge energy peaks
    row_energy = grad_y.mean(axis=1)
    y_lo = int(round(0.22 * h))
    y_hi = int(round(0.58 * h))
    horizon_y = int(y_lo + int(np.argmax(row_energy[y_lo:y_hi])))

    # Evaluate ground support smoothness across lower band [max(horizon_y+12, 0.62*h), 0.94*h]
    g_top = max(horizon_y + int(0.08 * h), int(round(0.62 * h)))
    g_bot = int(round(0.94 * h))
    if g_top >= g_bot - 8:
        g_top = int(round(0.66 * h))
        g_bot = int(round(0.94 * h))

    # Find horizontally smoothest ground contact column in central [0.24*w, 0.76*w]
    col_lo = int(round(0.24 * w))
    col_hi = int(round(0.76 * w))
    band_edges = edge_mag[g_top:g_bot, col_lo:col_hi]
    # Smooth along x with a window of ~20% width
    win = max(5, int(round(0.20 * w)))
    col_scores = band_edges.mean(axis=0)
    kernel = np.ones(win, dtype=np.float32) / win
    smooth_col = np.convolve(col_scores, kernel, mode="same")
    best_x_rel = int(np.argmin(smooth_col))
    anchor_x = int(col_lo + best_x_rel)

    # Find best contact y within [g_top + 0.25*(g_bot-g_top), g_bot - 4]
    y_cand_lo = int(g_top + 0.25 * (g_bot - g_top))
    y_cand_hi = max(y_cand_lo + 2, g_bot - 4)
    row_edges_lower = edge_mag[y_cand_lo:y_cand_hi, max(0, anchor_x - win // 2) : min(w, anchor_x + win // 2)]
    row_mean = row_edges_lower.mean(axis=1)
    # Slight preference for lower-middle support plane rather than touching extreme bottom edge
    bias = np.linspace(0.02, 0.0, len(row_mean), dtype=np.float32)
    best_y_rel = int(np.argmin(row_mean + bias))
    anchor_y = int(y_cand_lo + best_y_rel)

    # Confidence based on ground smoothness and contrast vs upper region
    lower_clutter = float(band_edges.mean())
    confidence = float(np.clip(1.0 - lower_clutter * 1.6, 0.15, 0.98))

    # Ground placement trapezoid polygon in pixel coordinates
    poly = [
        [int(round(0.18 * w)), g_top],
        [int(round(0.82 * w)), g_top],
        [int(round(0.92 * w)), g_bot],
        [int(round(0.08 * w)), g_bot],
    ]
    return {
        "horizon_y": horizon_y,
        "horizon_y_norm": round(horizon_y / float(h), 4),
        "ground_anchor_x": anchor_x,
        "ground_anchor_y": anchor_y,
        "ground_anchor_x_norm": round(anchor_x / float(w), 4),
        "ground_anchor_y_norm": round(anchor_y / float(h), 4),
        "support_polygon_px": poly,
        "placement_confidence": round(confidence, 4),
        "human_review_status": "pending_review",
    }


def run_clean_backgrounds(
    cfg: Mapping[str, Any],
    project_root: Path,
    detector: Optional[Any] = None,
    borderline_low_conf: float = 0.08,
    min_placement_confidence: float = 0.20,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Stage 1 vehicle-detection background cleaning + placement anchor estimation."""
    t0 = time.perf_counter()
    seed = int(cfg["dataset"]["seed"])
    bg_cfg = cfg["background_cleaning"]
    conf_thr = float(bg_cfg["confidence_threshold"])
    reject_classes = {str(c).lower() for c in bg_cfg.get("reject_classes", DEFAULT_REJECT_CLASSES)}
    manual_audit_n = int(bg_cfg.get("manual_audit_per_category", 50))

    bg_splits_path = project_root / "data" / "work" / "splits" / "background_splits.parquet"
    if not bg_splits_path.is_file():
        raise FileNotFoundError(
            "Background splits not found. Run `python run_pipeline.py split-sources` first."
        )

    bg_df = pd.read_parquet(bg_splits_path)
    clean_dir = project_root / "data" / "work" / "clean_bg"
    clean_dir.mkdir(parents=True, exist_ok=True)
    qc_csv_path = project_root / "reports" / "background_qc_report.csv"
    placement_parquet = clean_dir / "placement_records.parquet"
    checkpoint_jsonl = clean_dir / "clean_bg_progress.jsonl"

    if detector is None:
        detector = BackgroundVehicleDetector(
            primary_model=str(bg_cfg.get("detector", "YOLO11x")),
            fallback_model=str(bg_cfg.get("fallback_detector", "YOLOv8x")),
        )
    det_name = getattr(detector, "detector_name", type(detector).__name__)
    det_ver = getattr(detector, "detector_version", "custom")

    # Resume existing verified records
    done_records: Dict[str, Dict[str, Any]] = {}
    if not force and checkpoint_jsonl.is_file():
        with checkpoint_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_records[rec["background_source_id"]] = rec
    elif force and checkpoint_jsonl.is_file():
        checkpoint_jsonl.unlink()

    all_records: List[Dict[str, Any]] = []
    placement_rows: List[Dict[str, Any]] = []
    pending_rows = []
    for row in bg_df.itertuples(index=False):
        bg_id = str(row.background_source_id)
        if bg_id in done_records:
            rec = done_records[bg_id]
            all_records.append(rec)
            if rec["decision"] == "accepted":
                placement_rows.append(rec["placement_record"])
        else:
            pending_rows.append(row)

    batch_size = 64 if hasattr(detector, "detect_batch") else 1
    det_min_conf = min(borderline_low_conf, conf_thr)

    with checkpoint_jsonl.open("a", encoding="utf-8", newline="") as ckpt_f:
        pbar = tqdm(total=len(pending_rows), desc="Stage 1 Clean BG", unit="img")
        for start in range(0, len(pending_rows), batch_size):
            chunk = pending_rows[start : start + batch_size]
            prep_items = []
            valid_paths: List[Path] = []
            valid_indices: List[int] = []

            for i_in_chunk, row in enumerate(chunk):
                bg_id = str(row.background_source_id)
                src_path = Path(row.image_path)
                safe_stem = Path(bg_id.replace("/", "__").replace("\\", "__")).stem
                norm_path = clean_dir / "normalized" / str(row.split_name) / str(row.background_name) / f"{safe_stem}.png"
                ok_res, res_rule, orig_wh, actual_path = normalize_background_image(src_path, norm_path)
                prep_items.append((row, src_path, ok_res, res_rule, orig_wh, actual_path))
                if ok_res:
                    valid_paths.append(actual_path)
                    valid_indices.append(i_in_chunk)

            if valid_paths:
                if hasattr(detector, "detect_batch"):
                    batch_dets = detector.detect_batch(valid_paths, min_conf=det_min_conf)
                else:
                    batch_dets = [detector.detect(p, min_conf=det_min_conf) for p in valid_paths]
            else:
                batch_dets = []
            dets_by_pos = {pos: dets for pos, dets in zip(valid_indices, batch_dets)}

            for i_in_chunk, (row, src_path, ok_res, res_rule, orig_wh, actual_path) in enumerate(prep_items):
                bg_id = str(row.background_source_id)
                detections: List[Detection] = dets_by_pos.get(i_in_chunk, [])
                decision = "accepted"
                rejection_reason = ""
                placement: Dict[str, Any] = {}

                if not ok_res:
                    decision = "rejected"
                    rejection_reason = res_rule
                else:
                    veh_dets = [d for d in detections if d.class_name.lower() in reject_classes]
                    hard_hits = [d for d in veh_dets if d.confidence >= conf_thr]
                    soft_hits = [d for d in veh_dets if borderline_low_conf <= d.confidence < conf_thr]

                    if hard_hits:
                        decision = "rejected"
                        top = max(hard_hits, key=lambda d: d.confidence)
                        rejection_reason = f"vehicle_detected:{top.class_name}@{top.confidence:.3f}"
                    else:
                        with Image.open(actual_path) as im:
                            arr = np.asarray(im.convert("RGB"))
                        placement = estimate_ground_placement_record(arr)
                        placement.update(
                            {
                                "background_source_id": bg_id,
                                "split_name": str(row.split_name),
                                "split": int(row.split),
                                "place": int(row.place),
                                "background_name": str(row.background_name),
                                "clean_image_path": str(actual_path),
                                "place_filename": str(row.place_filename),
                            }
                        )
                        if placement["placement_confidence"] < min_placement_confidence:
                            decision = "rejected"
                            rejection_reason = (
                                f"low_placement_confidence:{placement['placement_confidence']:.3f}"
                            )
                        elif soft_hits:
                            decision = "needs_review"
                            top = max(soft_hits, key=lambda d: d.confidence)
                            rejection_reason = f"borderline_vehicle:{top.class_name}@{top.confidence:.3f}"

                rec = {
                    "background_source_id": bg_id,
                    "split_name": str(row.split_name),
                    "split": int(row.split),
                    "place": int(row.place),
                    "background_name": str(row.background_name),
                    "place_filename": str(row.place_filename),
                    "source_image_path": str(src_path),
                    "clean_image_path": str(actual_path) if ok_res else "",
                    "orig_width": int(orig_wh[0]),
                    "orig_height": int(orig_wh[1]),
                    "resolution_rule": res_rule,
                    "detector_name": det_name,
                    "detector_version": det_ver,
                    "confidence_threshold": conf_thr,
                    "detections_json": json.dumps(
                        [
                            {"class": d.class_name, "conf": round(d.confidence, 4), "bbox": [round(x, 1) for x in d.bbox_xyxy]}
                            for d in detections
                        ]
                    ),
                    "max_vehicle_conf": round(
                        max((d.confidence for d in detections if d.class_name.lower() in reject_classes), default=0.0),
                        4,
                    ),
                    "decision": decision,
                    "rejection_reason": rejection_reason,
                    "placement_record": placement,
                }
                ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                all_records.append(rec)
                if decision == "accepted":
                    placement_rows.append(placement)
            ckpt_f.flush()
            pbar.update(len(chunk))
        pbar.close()

    # Write flat CSV report (without nested dict)
    csv_fields = [
        "background_source_id",
        "split_name",
        "split",
        "place",
        "background_name",
        "place_filename",
        "clean_image_path",
        "orig_width",
        "orig_height",
        "resolution_rule",
        "detector_name",
        "detector_version",
        "confidence_threshold",
        "max_vehicle_conf",
        "decision",
        "rejection_reason",
        "detections_json",
    ]
    write_csv(qc_csv_path, all_records, fieldnames=csv_fields)

    if placement_rows:
        pl_df = pd.DataFrame(placement_rows)
        pl_df["support_polygon_json"] = pl_df["support_polygon_px"].apply(json.dumps)
        pl_df = pl_df.drop(columns=["support_polygon_px"])
        pl_df.to_parquet(placement_parquet, index=False)
    else:
        pd.DataFrame(columns=["background_source_id", "split_name", "place", "background_name", "clean_image_path"]).to_parquet(
            placement_parquet, index=False
        )

    # Generate contact sheets for all 8 categories (up to manual_audit_n accepted candidates each)
    sheets_dir = project_root / "reports" / "contact_sheets" / "clean_backgrounds"
    contact_sheets: Dict[str, str] = {}
    by_category_summary: Dict[str, Dict[str, int]] = {}
    for bg_name in BACKGROUND_CLASSES:
        cat_recs = [r for r in all_records if r["background_name"] == bg_name]
        accepted = [r for r in cat_recs if r["decision"] == "accepted"]
        rejected = [r for r in cat_recs if r["decision"] == "rejected"]
        needs_rev = [r for r in cat_recs if r["decision"] == "needs_review"]
        by_category_summary[bg_name] = {
            "total": len(cat_recs),
            "accepted": len(accepted),
            "rejected": len(rejected),
            "needs_review": len(needs_rev),
        }
        sample = accepted[:manual_audit_n]
        sheet_path = sheets_dir / f"clean_bg_{bg_name}.jpg"
        build_grid_contact_sheet(
            [(r["clean_image_path"], f"{r['split_name'][:2]}:{Path(r['background_source_id']).stem}") for r in sample],
            output_path=sheet_path,
            cols=10,
            tile_size=(128, 128),
            title=f"Cleaned Backgrounds: {bg_name} ({len(sample)}/{len(accepted)} accepted)",
        )
        contact_sheets[bg_name] = str(sheet_path)

    summary = {
        "timestamp_utc": utc_now_iso(),
        "detector_name": det_name,
        "detector_version": det_ver,
        "confidence_threshold": conf_thr,
        "reject_classes": sorted(reject_classes),
        "total_scanned": len(all_records),
        "accepted": sum(r["decision"] == "accepted" for r in all_records),
        "rejected": sum(r["decision"] == "rejected" for r in all_records),
        "needs_review": sum(r["decision"] == "needs_review" for r in all_records),
        "by_category": by_category_summary,
        "manual_audit_target_per_category": manual_audit_n,
        "contact_sheets": contact_sheets,
        "placement_records_path": str(placement_parquet),
    }
    write_json(project_root / "reports" / "background_qc_summary.json", summary)

    CheckpointManager(project_root).save(
        "stage1_clean_bg",
        {
            "status": "completed",
            "detector_name": det_name,
            "accepted": summary["accepted"],
            "rejected": summary["rejected"],
        },
    )
    record_run_event(
        project_root,
        stage="clean-backgrounds",
        status="completed",
        seed=seed,
        model_versions={"detector": det_name, "version": det_ver},
        params={"confidence_threshold": conf_thr, "reject_classes": sorted(reject_classes)},
        runtime_sec=time.perf_counter() - t0,
        details={"accepted": summary["accepted"], "rejected": summary["rejected"], "needs_review": summary["needs_review"]},
    )
    return summary
