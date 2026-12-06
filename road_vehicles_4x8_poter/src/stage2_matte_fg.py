"""Stage 2 — Foreground instance filtering and BiRefNet estimated soft-alpha matte bank.

Non-negotiable specification rules (Section 8):
- NEVER use COCO polygon masks. Use BiRefNet estimated soft alpha ONLY.
- Instance filtering:
  * positive width/height within image bounds;
  * reject severe truncation (Open Images IsTruncated=1 or bbox flush against border);
  * reject tiny or excessively large bbox area fractions;
  * reject heavy occlusion (IsOccluded=1 / IsGroupOf=1 / iscrowd=1);
  * reject overlap with other vehicles (IoA > 0.02);
  * reject overlap with Person/rider (IoA > 0.02):
    - If Open Images COCO export has Person annotations, check directly.
    - If NOT present, NEVER silently claim rider overlap was checked: require either a
      documented person detector (YOLO person class) or fail explicitly.
- BiRefNet extraction:
  * crop around target bbox with 10–15% context padding (default 12.5%), preserving aspect ratio;
  * run BiRefNet to estimate foreground probability/soft alpha;
  * apply target bbox as spatial prior to verify mask belongs to intended instance;
  * conservative refinement preserving thin structures (do NOT hallucinate spokes or
    auto-fill large holes);
  * save RGBA crop to data/work/matte_fg/{split}/{class_name}/{instance_id}.png;
  * record all required QC metrics + BiRefNet checkpoint/version + crop coordinates.
- Generate per-class matte contact sheets (>= 50 per class when available) for manual review.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .utils.config import (
    FOREGROUND_CLASSES,
    CheckpointManager,
    record_run_event,
    utc_now_iso,
    write_csv,
    write_json,
)
from .utils.contact_sheets import build_grid_contact_sheet


def bbox_xywh_to_xyxy(bbox: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in bbox[:4]]
    return (x, y, x + w, y + h)


def compute_ioa(
    target_xyxy: Tuple[float, float, float, float],
    other_xyxy: Tuple[float, float, float, float],
) -> float:
    """Intersection over Target Area: intersection(target, other) / area(target)."""
    tx1, ty1, tx2, ty2 = target_xyxy
    ox1, oy1, ox2, oy2 = other_xyxy
    t_area = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
    if t_area <= 0.0:
        return 0.0
    ix1, iy1 = max(tx1, ox1), max(ty1, oy1)
    ix2, iy2 = min(tx2, ox2), min(ty2, oy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / t_area)


class BiRefNetMattePredictor:
    """BiRefNet soft-alpha estimator supporting HuggingFace PyTorch or local ONNX checkpoint."""

    def __init__(
        self,
        model_id: str = "ZhengPeng7/BiRefNet",
        onnx_path: Optional[Path | str] = None,
        input_size: int = 1024,
        device: Optional[str] = None,
    ):
        self.input_size = int(input_size)
        self.onnx_path = Path(onnx_path) if onnx_path else None
        if self.onnx_path is not None:
            import onnxruntime as ort

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self.session = ort.InferenceSession(str(self.onnx_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.backend = "onnxruntime"
            self.model_version = f"BiRefNet-ONNX:{self.onnx_path.name}"
            self.model = None
        else:
            import torch
            from transformers import AutoModelForImageSegmentation

            self.device = torch.device(
                device or ("cuda" if torch.cuda.is_available() else "cpu")
            )
            self.model = AutoModelForImageSegmentation.from_pretrained(
                model_id, trust_remote_code=True
            ).to(self.device)
            self.model.eval()
            self.backend = "transformers"
            self.model_version = f"BiRefNet-HF:{model_id}"
            self.session = None

    def predict_alpha_batch(self, crops_rgb: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Batch-predict soft alpha float32 arrays in [0, 1] for a list of RGB crops."""
        if not crops_rgb:
            return []
        if self.backend == "onnxruntime" or len(crops_rgb) == 1:
            return [self.predict_alpha(c) for c in crops_rgb]

        import torch

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        batch_np = []
        orig_shapes = []
        for crop_rgb in crops_rgb:
            h, w = crop_rgb.shape[:2]
            orig_shapes.append((w, h))
            resized = cv2.resize(crop_rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
            x = (resized.astype(np.float32) / 255.0 - mean) / std
            batch_np.append(np.transpose(x, (2, 0, 1)))
        batch_arr = np.stack(batch_np, axis=0)

        with torch.inference_mode():
            tensor = torch.from_numpy(batch_arr).to(self.device)
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    preds = self.model(tensor)
            else:
                preds = self.model(tensor)
            if isinstance(preds, (list, tuple)):
                preds = preds[-1]
            probs = torch.sigmoid(preds.float()).squeeze(1).detach().cpu().numpy()

        out: List[np.ndarray] = []
        for prob, (w, h) in zip(probs, orig_shapes):
            alpha = cv2.resize(prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            out.append(np.clip(alpha, 0.0, 1.0))
        return out

    def predict_alpha(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Return estimated soft alpha float32 array in [0, 1] matching crop_rgb HxW."""
        h, w = crop_rgb.shape[:2]
        resized = cv2.resize(crop_rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x - mean) / std
        x = np.transpose(x, (2, 0, 1))[None, ...]

        if self.backend == "onnxruntime":
            out = self.session.run(None, {self.input_name: x})[-1]
            pred = out[0, 0] if out.ndim == 4 else out[0]
            if pred.min() < 0.0 or pred.max() > 1.0:
                pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
        else:
            import torch

            with torch.inference_mode():
                tensor = torch.from_numpy(x).to(self.device)
                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        preds = self.model(tensor)
                else:
                    preds = self.model(tensor)
                if isinstance(preds, (list, tuple)):
                    preds = preds[-1]
                prob = torch.sigmoid(preds.float()).squeeze().detach().cpu().numpy()
                pred = prob

        alpha = cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0)


class YOLOPersonFallbackDetector:
    """Documented person detector fallback when Open Images export lacks Person annotations."""

    def __init__(self, model_name: str = "yolo11x.pt", conf: float = 0.20):
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.conf = float(conf)
        self.detector_name = f"yolo_person_fallback:{model_name}"

    def detect_persons(self, image_path: Path) -> List[Tuple[float, float, float, float]]:
        results = self.model.predict(str(image_path), conf=self.conf, classes=[0], verbose=False)
        boxes: List[Tuple[float, float, float, float]] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes.xyxy.cpu().numpy().tolist():
                boxes.append((float(box[0]), float(box[1]), float(box[2]), float(box[3])))
        return boxes


def crop_with_context_padding(
    image_rgb: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    pad_frac: float = 0.125,
) -> Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Crop around target bbox with 10–15% context padding preserving aspect ratio.

    Returns:
        crop_rgb, crop_xyxy_in_src, target_bbox_xyxy_in_crop
    """
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad_x = bw * pad_frac
    pad_y = bh * pad_frac

    cx1 = max(0, int(np.floor(x1 - pad_x)))
    cy1 = max(0, int(np.floor(y1 - pad_y)))
    cx2 = min(w, int(np.ceil(x2 + pad_x)))
    cy2 = min(h, int(np.ceil(y2 + pad_y)))

    crop = image_rgb[cy1:cy2, cx1:cx2].copy()
    local_bbox = (
        max(0, int(round(x1 - cx1))),
        max(0, int(round(y1 - cy1))),
        min(cx2 - cx1, int(round(x2 - cx1))),
        min(cy2 - cy1, int(round(y2 - cy1))),
    )
    return crop, (cx1, cy1, cx2, cy2), local_bbox


def refine_alpha_with_spatial_prior(
    raw_alpha: np.ndarray,
    local_bbox: Tuple[int, int, int, int],
    bin_thr: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Use target bbox as spatial prior, suppress disconnected external blobs,
    preserve thin structures (no large-hole auto-fill), and compute all mask QC metrics.
    """
    h, w = raw_alpha.shape[:2]
    bx1, by1, bx2, by2 = local_bbox
    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    bbox_mask[by1:by2, bx1:bx2] = 1
    bbox_area = max(1, int(bbox_mask.sum()))

    binary = (raw_alpha >= bin_thr).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    total_fg_pixels = int(binary.sum())
    keep_mask = np.zeros((h, w), dtype=np.uint8)
    kept_areas: List[int] = []

    if num_labels > 1:
        for lbl in range(1, num_labels):
            comp = (labels == lbl)
            comp_area = int(stats[lbl, cv2.CC_STAT_AREA])
            overlap_in_bbox = int(np.logical_and(comp, bbox_mask == 1).sum())
            # Keep components anchored inside target bbox (>= 35% of component inside bbox)
            if comp_area > 0 and (overlap_in_bbox / float(comp_area)) >= 0.35:
                keep_mask[comp] = 1
                kept_areas.append(comp_area)

    # Conservative soft-alpha preservation: dilate keep_mask slightly (2px) so soft edges & thin spokes survive
    if keep_mask.sum() > 0:
        dilated = cv2.dilate(keep_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        refined = raw_alpha * dilated.astype(np.float32)
    else:
        refined = np.zeros_like(raw_alpha, dtype=np.float32)

    refined_bin = (refined >= bin_thr).astype(np.uint8)
    mask_area = int(refined_bin.sum())
    alpha_occupancy = float(refined.mean())
    mask_to_bbox_ratio = float(mask_area / float(bbox_area))
    largest_cc_ratio = float(max(kept_areas) / max(1, sum(kept_areas))) if kept_areas else 0.0

    # Leakage outside target bbox (before suppression, measures background contamination risk)
    outside_raw = int(np.logical_and(binary == 1, bbox_mask == 0).sum())
    leakage_outside_bbox = float(outside_raw / max(1, total_fg_pixels))

    # Boundary fragmentation: perimeter^2 / (4 * pi * area) normalized
    contours, _ = cv2.findContours(refined_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    boundary_fragmentation = float((perim**2) / max(1.0, 4.0 * np.pi * max(1, mask_area)))

    # Thin-structure continuity proxy: fraction of soft-alpha transition band retained inside kept mask
    soft_band = np.logical_and(raw_alpha >= 0.15, raw_alpha < 0.85)
    soft_in_bbox = int(np.logical_and(soft_band, bbox_mask == 1).sum())
    soft_retained = int(np.logical_and(np.logical_and(refined >= 0.15, refined < 0.85), bbox_mask == 1).sum())
    thin_structure_continuity = float(soft_retained / max(1, soft_in_bbox)) if soft_in_bbox > 0 else 1.0

    qc = {
        "alpha_occupancy": round(alpha_occupancy, 4),
        "mask_to_bbox_area_ratio": round(mask_to_bbox_ratio, 4),
        "largest_cc_ratio": round(largest_cc_ratio, 4),
        "boundary_fragmentation": round(boundary_fragmentation, 4),
        "leakage_outside_bbox": round(leakage_outside_bbox, 4),
        "thin_structure_continuity": round(thin_structure_continuity, 4),
        "num_kept_components": len(kept_areas),
        "mask_area_px": mask_area,
        "bbox_area_px": bbox_area,
    }
    return refined, qc


def evaluate_mask_qc(qc: Mapping[str, Any], is_truncated: bool) -> Tuple[str, str]:
    """Deterministic mask QC gate rejecting broken/contaminated/incomplete mattes."""
    if qc["mask_area_px"] < 256:
        return "rejected", "mask_too_small"
    if qc["mask_to_bbox_area_ratio"] < 0.12:
        return "rejected", f"missing_major_parts:ratio={qc['mask_to_bbox_area_ratio']:.3f}"
    if qc["mask_to_bbox_area_ratio"] > 1.15:
        return "rejected", f"excessive_mask_overflow:ratio={qc['mask_to_bbox_area_ratio']:.3f}"
    if qc["largest_cc_ratio"] < 0.55:
        return "rejected", f"fragmented_vehicle_mask:lcc={qc['largest_cc_ratio']:.3f}"
    if qc["leakage_outside_bbox"] > 0.35:
        return "rejected", f"background_contamination:leak={qc['leakage_outside_bbox']:.3f}"
    if is_truncated:
        return "rejected", "truncated_instance"
    return "accepted", ""


def run_matte_foregrounds(
    cfg: Mapping[str, Any],
    project_root: Path,
    matte_predictor: Optional[Any] = None,
    person_detector: Optional[Any] = None,
    birefnet_onnx_path: Optional[Path | str] = None,
    min_bbox_area_frac: float = 0.012,
    max_bbox_area_frac: float = 0.88,
    border_trunc_margin_px: float = 2.0,
    reject_any_is_occluded: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Stage 2 instance filtering + BiRefNet estimated soft-alpha matte extraction."""
    t0 = time.perf_counter()
    if cfg.get("sources", {}).get("foreground", {}).get("use_coco_polygon_masks", False):
        raise ValueError("COCO polygon masks are forbidden by specification; must use BiRefNet.")

    seed = int(cfg["dataset"]["seed"])
    fg_cfg = cfg["foreground"]
    pad_frac = float(fg_cfg.get("bbox_context_padding", 0.125))
    ioa_thr = float(fg_cfg.get("intersection_over_target_area_threshold", 0.02))
    reject_truncated = bool(fg_cfg.get("reject_truncated", True))
    reject_veh_overlap = bool(fg_cfg.get("reject_vehicle_overlap", True))
    person_check_required = bool(fg_cfg.get("person_overlap_check_required", True))
    manual_audit_n = int(fg_cfg.get("manual_mask_audit_per_class", 50))

    fg_splits_path = project_root / "data" / "work" / "splits" / "foreground_splits.parquet"
    aux_path = project_root / "data" / "work" / "deduplicated" / "foreground_aux_annotations.parquet"
    inv_report_path = project_root / "reports" / "source_inventory.json"
    if not fg_splits_path.is_file():
        raise FileNotFoundError(
            "Foreground splits not found. Run `python run_pipeline.py split-sources` first."
        )

    fg_df = pd.read_parquet(fg_splits_path)
    aux_df = pd.read_parquet(aux_path) if aux_path.is_file() else pd.DataFrame()
    has_coco_person = False
    if inv_report_path.is_file():
        inv_rep = json.loads(inv_report_path.read_text(encoding="utf-8"))
        has_coco_person = bool(inv_rep.get("foreground", {}).get("has_person_annotations", False))

    # Determine person overlap checking strategy — NEVER fabricate a check
    person_check_method = "coco_person_annotations"
    if person_check_required and not has_coco_person:
        if person_detector is None:
            try:
                person_detector = YOLOPersonFallbackDetector()
            except Exception as exc:
                raise RuntimeError(
                    "Open Images export does NOT contain Person annotations, and no fallback "
                    "person detector is available. Cannot claim rider overlap was checked. "
                    "Install ultralytics or provide an explicit person_detector / policy approval."
                ) from exc
        person_check_method = getattr(person_detector, "detector_name", "custom_person_detector")

    if matte_predictor is None:
        matte_predictor = BiRefNetMattePredictor(onnx_path=birefnet_onnx_path)
    model_version = getattr(matte_predictor, "model_version", type(matte_predictor).__name__)

    matte_root = project_root / "data" / "work" / "matte_fg"
    matte_root.mkdir(parents=True, exist_ok=True)
    ckpt_jsonl = matte_root / "matte_fg_progress.jsonl"

    # Build lookup of all vehicle boxes and aux boxes per source_image_id
    veh_boxes_by_img: Dict[str, List[Tuple[str, Tuple[float, float, float, float]]]] = {}
    for r in fg_df.itertuples(index=False):
        veh_boxes_by_img.setdefault(str(r.source_image_id), []).append(
            (str(r.foreground_instance_id), bbox_xywh_to_xyxy(r.bbox))
        )

    aux_veh_by_img: Dict[str, List[Tuple[float, float, float, float]]] = {}
    aux_person_by_img: Dict[str, List[Tuple[float, float, float, float]]] = {}
    if not aux_df.empty:
        for r in aux_df.itertuples(index=False):
            box = bbox_xywh_to_xyxy(r.bbox)
            if getattr(r, "aux_role", "") == "person":
                aux_person_by_img.setdefault(str(r.source_image_id), []).append(box)
            else:
                aux_veh_by_img.setdefault(str(r.source_image_id), []).append(box)

    # Cache fallback person detections per image
    detected_persons_cache: Dict[str, List[Tuple[float, float, float, float]]] = {}

    done_records: Dict[str, Dict[str, Any]] = {}
    if not force and ckpt_jsonl.is_file():
        with ckpt_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_records[rec["foreground_instance_id"]] = rec
    elif force and ckpt_jsonl.is_file():
        ckpt_jsonl.unlink()

    all_records: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []

    with ckpt_jsonl.open("a", encoding="utf-8", newline="") as ckpt_f:
        for row in tqdm(fg_df.itertuples(index=False), total=len(fg_df), desc="Stage 2 Matte FG", unit="inst"):
            inst_id = str(row.foreground_instance_id)
            if inst_id in done_records:
                rec = done_records[inst_id]
                all_records.append(rec)
                if rec["decision"] == "accepted":
                    manifest_rows.append(rec)
                continue

            src_img_id = str(row.source_image_id)
            src_path = Path(row.image_path)
            img_w, img_h = int(row.width), int(row.height)
            x, y, bw, bh = [float(v) for v in row.bbox[:4]]
            t_xyxy = (x, y, x + bw, y + bh)

            rejection_reason = ""
            trunc_status = "none"

            # 8.1 Instance filtering
            if bw <= 0 or bh <= 0 or x < -1.0 or y < -1.0 or (x + bw) > img_w + 1.0 or (y + bh) > img_h + 1.0:
                rejection_reason = "bbox_invalid_or_out_of_bounds"
            else:
                area_frac = (bw * bh) / max(1.0, float(img_w * img_h))
                touch_border = (
                    border_trunc_margin_px >= 0.0
                    and (
                        x <= border_trunc_margin_px
                        or y <= border_trunc_margin_px
                        or (x + bw) >= (img_w - border_trunc_margin_px)
                        or (y + bh) >= (img_h - border_trunc_margin_px)
                    )
                )
                if int(getattr(row, "is_truncated", 0)) == 1 or touch_border:
                    trunc_status = "truncated"
                    if reject_truncated:
                        rejection_reason = "severe_truncation"
                elif reject_any_is_occluded and int(getattr(row, "is_occluded", 0)) == 1:
                    rejection_reason = "heavy_occlusion"
                elif int(getattr(row, "is_group_of", 0)) == 1 or int(getattr(row, "iscrowd", 0)) == 1:
                    rejection_reason = "group_or_crowd_annotation"
                elif area_frac < min_bbox_area_frac:
                    rejection_reason = f"bbox_too_small:{area_frac:.4f}"
                elif area_frac > max_bbox_area_frac:
                    rejection_reason = f"bbox_too_large:{area_frac:.4f}"

            # Vehicle overlap check (IoA > 0.02)
            max_veh_ioa = 0.0
            if not rejection_reason and reject_veh_overlap:
                for other_id, other_box in veh_boxes_by_img.get(src_img_id, []):
                    if other_id == inst_id:
                        continue
                    max_veh_ioa = max(max_veh_ioa, compute_ioa(t_xyxy, other_box))
                for other_box in aux_veh_by_img.get(src_img_id, []):
                    max_veh_ioa = max(max_veh_ioa, compute_ioa(t_xyxy, other_box))
                if max_veh_ioa > ioa_thr:
                    rejection_reason = f"vehicle_overlap_ioa:{max_veh_ioa:.4f}"

            # Person/rider overlap check (IoA > 0.02)
            max_person_ioa = 0.0
            if not rejection_reason and person_check_required:
                if has_coco_person:
                    p_boxes = aux_person_by_img.get(src_img_id, [])
                else:
                    if src_img_id not in detected_persons_cache:
                        detected_persons_cache[src_img_id] = person_detector.detect_persons(src_path)
                    p_boxes = detected_persons_cache[src_img_id]
                for p_box in p_boxes:
                    max_person_ioa = max(max_person_ioa, compute_ioa(t_xyxy, p_box))
                if max_person_ioa > ioa_thr:
                    rejection_reason = f"person_overlap_ioa:{max_person_ioa:.4f}"

            matte_path_str = ""
            crop_coords = [0, 0, 0, 0]
            qc: Dict[str, Any] = {
                "alpha_occupancy": 0.0,
                "mask_to_bbox_area_ratio": 0.0,
                "largest_cc_ratio": 0.0,
                "boundary_fragmentation": 0.0,
                "leakage_outside_bbox": 0.0,
                "thin_structure_continuity": 0.0,
                "num_kept_components": 0,
                "mask_area_px": 0,
                "bbox_area_px": int(max(0.0, bw * bh)),
            }

            if rejection_reason:
                decision = "rejected"
            else:
                with Image.open(src_path) as im:
                    img_rgb = np.asarray(im.convert("RGB"))
                crop_rgb, crop_xyxy, local_bbox = crop_with_context_padding(img_rgb, t_xyxy, pad_frac=pad_frac)
                crop_coords = list(crop_xyxy)
                raw_alpha = matte_predictor.predict_alpha(crop_rgb)
                refined_alpha, qc = refine_alpha_with_spatial_prior(raw_alpha, local_bbox)
                decision, mask_reason = evaluate_mask_qc(qc, is_truncated=(trunc_status == "truncated"))
                if decision != "accepted":
                    rejection_reason = mask_reason
                else:
                    # Save tight-padded RGBA PNG to matte bank
                    alpha_u8 = np.clip(np.round(refined_alpha * 255.0), 0, 255).astype(np.uint8)
                    rgba = np.dstack([crop_rgb, alpha_u8])
                    out_dir = matte_root / str(row.split_name) / str(row.class_name)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    safe_id = inst_id.replace("/", "_").replace("\\", "_")
                    out_path = out_dir / f"{safe_id}.png"
                    Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG")
                    matte_path_str = str(out_path.resolve())

            rec = {
                "foreground_instance_id": inst_id,
                "source_image_id": src_img_id,
                "annotation_id": str(row.annotation_id),
                "split_name": str(row.split_name),
                "split": int(row.split),
                "y": int(row.y),
                "class_name": str(row.class_name),
                "dup_cluster_id": str(row.dup_cluster_id),
                "license": str(row.license),
                "source_image_path": str(src_path),
                "matte_path": matte_path_str,
                "crop_coords_json": json.dumps(crop_coords),
                "pad_frac": pad_frac,
                "model_version": model_version,
                "mask_source": "birefnet_estimated_soft_alpha",
                "use_coco_polygon_masks": False,
                "person_check_method": person_check_method,
                "max_vehicle_ioa": round(max_veh_ioa, 4),
                "max_person_ioa": round(max_person_ioa, 4),
                "truncation_status": trunc_status,
                "contamination_flag": bool(qc["leakage_outside_bbox"] > 0.35 or max_veh_ioa > ioa_thr or max_person_ioa > ioa_thr),
                "human_review_status": "pending_review" if decision == "accepted" else "auto_rejected",
                "decision": decision,
                "rejection_reason": rejection_reason,
                **qc,
            }
            ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ckpt_f.flush()
            all_records.append(rec)
            if decision == "accepted":
                manifest_rows.append(rec)

    # Save manifests & QC reports
    manifest_parquet = matte_root / "foreground_matte_manifest.parquet"
    if manifest_rows:
        pd.DataFrame(manifest_rows).to_parquet(manifest_parquet, index=False)
    else:
        pd.DataFrame(columns=["foreground_instance_id", "split_name", "y", "class_name", "matte_path"]).to_parquet(
            manifest_parquet, index=False
        )

    write_csv(project_root / "reports" / "foreground_qc_report.csv", all_records)

    # Per-class summaries and rejection breakdown + contact sheets
    sheets_dir = project_root / "reports" / "contact_sheets" / "foreground_mattes"
    by_class_summary: Dict[str, Any] = {}
    contact_sheets: Dict[str, str] = {}
    for cls_name in FOREGROUND_CLASSES:
        c_recs = [r for r in all_records if r["class_name"] == cls_name]
        acc = [r for r in c_recs if r["decision"] == "accepted"]
        rej = [r for r in c_recs if r["decision"] == "rejected"]
        reason_counts: Dict[str, int] = {}
        for r in rej:
            key = r["rejection_reason"].split(":")[0]
            reason_counts[key] = reason_counts.get(key, 0) + 1
        by_class_summary[cls_name] = {
            "total": len(c_recs),
            "accepted": len(acc),
            "rejected": len(rej),
            "rejection_rate": round(len(rej) / max(1, len(c_recs)), 4),
            "rejection_reasons": reason_counts,
        }
        sample = acc[:manual_audit_n]
        sheet_path = sheets_dir / f"matte_{cls_name}.jpg"
        build_grid_contact_sheet(
            [(r["matte_path"], f"{r['split_name'][:2]}:{r['foreground_instance_id'][:18]}") for r in sample],
            output_path=sheet_path,
            cols=10,
            tile_size=(128, 128),
            title=f"BiRefNet Soft-Alpha Mattes: {cls_name} ({len(sample)}/{len(acc)} accepted)",
        )
        contact_sheets[cls_name] = str(sheet_path)

    summary = {
        "timestamp_utc": utc_now_iso(),
        "model_version": model_version,
        "mask_output": "estimated_soft_alpha",
        "use_coco_polygon_masks": False,
        "person_check_method": person_check_method,
        "ioa_threshold": ioa_thr,
        "bbox_context_padding": pad_frac,
        "total_instances": len(all_records),
        "accepted": sum(r["decision"] == "accepted" for r in all_records),
        "rejected": sum(r["decision"] == "rejected" for r in all_records),
        "by_class": by_class_summary,
        "manual_audit_target_per_class": manual_audit_n,
        "contact_sheets": contact_sheets,
        "matte_manifest_path": str(manifest_parquet),
    }
    write_json(project_root / "reports" / "foreground_qc_summary.json", summary)

    CheckpointManager(project_root).save(
        "stage2_matte_fg",
        {
            "status": "completed",
            "model_version": model_version,
            "accepted": summary["accepted"],
            "rejected": summary["rejected"],
        },
    )
    record_run_event(
        project_root,
        stage="matte-foregrounds",
        status="completed",
        seed=seed,
        model_versions={"matte_model": model_version, "person_check": person_check_method},
        params={"pad_frac": pad_frac, "ioa_threshold": ioa_thr},
        runtime_sec=time.perf_counter() - t0,
        details={"accepted": summary["accepted"], "rejected": summary["rejected"]},
    )
    return summary
