from __future__ import annotations

import hashlib

from pathlib import Path

from typing import *

import cv2

import numpy as np

from PIL import Image

EXPECTED_OUTPUT_WIDTH=EXPECTED_OUTPUT_HEIGHT=256

EXPECTED_OUTPUT_QUALITY=90

EXPECTED_JPEG_SUBSAMPLING=2

def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def compute_phash64(image_or_path: Path | str | Image.Image | np.ndarray) -> str:
    """Compute a deterministic 64-bit DCT perceptual hash (16 hex chars).

    Algorithm:
    1. Convert to grayscale luminance.
    2. Resize to 32x32 with Lanczos/Area interpolation.
    3. Compute 2D Type-II DCT via cv2.dct.
    4. Take top-left 8x8 low-frequency block; compare each coefficient (excluding DC)
       to the median of the 63 AC coefficients.
    5. Pack 64 bits into a 16-char lowercase hex string.
    """
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as im:
            gray = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    elif isinstance(image_or_path, Image.Image):
        gray = np.asarray(
            image_or_path.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    else:
        arr = np.asarray(image_or_path)
        if arr.ndim == 3:
            gray_u8 = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
        else:
            gray_u8 = arr
        gray = cv2.resize(gray_u8, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)

    dct = cv2.dct(gray)
    low = dct[:8, :8].flatten()
    median = float(np.median(low[1:]))
    bits = (low > median).astype(np.uint64)
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | b
    return f"{int(val):016x}"

def _tight_rgba_crop(rgba: np.ndarray, alpha_thr: int = 12) -> np.ndarray:
    """Crop RGBA to tight foreground bounding box while preserving full vehicle."""
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha >= alpha_thr)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("Foreground RGBA matte has empty alpha.")
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    return rgba[y1:y2, x1:x2]

def _harmonize_lab(
    fg_rgb: np.ndarray,
    fg_alpha: np.ndarray,
    bg_patch_rgb: np.ndarray,
    strength: float = 0.35,
) -> np.ndarray:
    """Class-neutral CIE-LAB color harmonization weighted by `strength`."""
    if strength <= 0.0:
        return fg_rgb
    mask = fg_alpha >= 0.25
    if not np.any(mask):
        return fg_rgb

    fg_lab = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_patch_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    out_lab = fg_lab.copy()
    for ch in range(3):
        fg_vals = fg_lab[:, :, ch][mask]
        fg_mean = float(fg_vals.mean())
        fg_std = max(float(fg_vals.std()), 4.0)
        bg_mean = float(bg_lab[:, :, ch].mean())
        bg_std = max(float(bg_lab[:, :, ch].std()), 4.0)

        # Gentle transfer capped to prevent unnatural color shifts
        ratio = float(np.clip(bg_std / fg_std, 0.70, 1.35))
        transferred = (fg_lab[:, :, ch] - fg_mean) * ratio + bg_mean
        # Weight L slightly less aggressively than chromatic channels or uniformly by strength
        ch_strength = strength * (0.85 if ch == 0 else 1.0)
        out_lab[:, :, ch] = (1.0 - ch_strength) * fg_lab[:, :, ch] + ch_strength * transferred

    out_lab = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)

def _feather_alpha(alpha_f: np.ndarray, feather_px: float) -> np.ndarray:
    """Apply subtle 0.5–1.0px edge feathering without eroding thin interior structures."""
    if feather_px <= 0.0:
        return alpha_f
    blurred = cv2.GaussianBlur(alpha_f, (0, 0), sigmaX=feather_px, sigmaY=feather_px)
    # Only feather near boundary transition so interior stays crisp
    eroded = cv2.erode((alpha_f >= 0.90).astype(np.float32), np.ones((3, 3), dtype=np.uint8))
    return np.clip(np.maximum(alpha_f * eroded, blurred), 0.0, 1.0)

def _render_contact_shadow(
    canvas_rgb: np.ndarray,
    fg_alpha_placed: np.ndarray,
    paste_x: int,
    paste_y: int,
    fg_w: int,
    fg_h: int,
    shadow_opacity: float,
    shadow_blur_px: float,
    shadow_y_offset_px: int,
) -> np.ndarray:
    """Render a soft class-neutral contact shadow beneath wheel/tire contact points."""
    h, w = canvas_rgb.shape[:2]
    # Locate bottom 10% band of foreground alpha (tire/wheel contact line)
    band_top = max(0, paste_y + int(round(fg_h * 0.88)))
    band_bot = min(h, paste_y + fg_h)
    contact_band = fg_alpha_placed[band_top:band_bot, max(0, paste_x) : min(w, paste_x + fg_w)]
    col_has_contact = (contact_band.max(axis=0) >= 0.25) if contact_band.size else np.array([], dtype=bool)

    shadow_mask = np.zeros((h, w), dtype=np.float32)
    if np.any(col_has_contact):
        xs = np.where(col_has_contact)[0]
        cx = paste_x + int(round(0.5 * (xs.min() + xs.max())))
        rx = max(6, int(round(0.52 * (xs.max() - xs.min() + 1))))
    else:
        cx = paste_x + fg_w // 2
        rx = max(6, int(round(0.45 * fg_w)))
    cy = min(h - 2, paste_y + fg_h - 1 + shadow_y_offset_px)
    ry = max(3, int(round(max(4.0, fg_h * 0.065))))

    cv2.ellipse(shadow_mask, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 1.0, -1)
    # Add tighter core shadow right under contact strip for realistic grounding
    cv2.ellipse(shadow_mask, (cx, max(0, cy - 1)), (max(4, int(rx * 0.85)), max(2, ry // 2)), 0.0, 0.0, 360.0, 0.65, -1)
    shadow_mask = np.clip(shadow_mask, 0.0, 1.0)
    shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), sigmaX=shadow_blur_px, sigmaY=max(1.0, shadow_blur_px * 0.6))
    shadow_mask = np.clip(shadow_mask * shadow_opacity, 0.0, 0.85)

    out = canvas_rgb.astype(np.float32) * (1.0 - shadow_mask[:, :, None])
    return np.clip(out, 0.0, 255.0).astype(np.uint8)

def composite_single_image(
    fg_rgba_path: Path,
    bg_path: Path,
    ground_anchor_xy: Tuple[int, int],
    output_path: Path,
    rng: np.random.Generator,
    scale_range: Tuple[float, float] = (0.35, 0.65),
    lab_strength: float = 0.35,
    feather_range: Tuple[float, float] = (0.5, 1.0),
    canvas_size: Tuple[int, int] = (EXPECTED_OUTPUT_WIDTH, EXPECTED_OUTPUT_HEIGHT),
    jpeg_quality: int = EXPECTED_OUTPUT_QUALITY,
    jpeg_subsampling: int = EXPECTED_JPEG_SUBSAMPLING,
    replay_placement_anchor: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Composite one foreground matte onto one clean background using the unified pipeline.

    Returns full compositing telemetry and provenance parameters.
    """
    cw, ch = canvas_size
    with Image.open(bg_path) as bg_im:
        bg_rgb = np.asarray(bg_im.convert("RGB"))
    if bg_rgb.shape[0] != ch or bg_rgb.shape[1] != cw:
        raise ValueError(
            f"Background {bg_path} must already be normalized to {cw}x{ch}, got {bg_rgb.shape[1]}x{bg_rgb.shape[0]}."
        )

    with Image.open(fg_rgba_path) as fg_im:
        fg_rgba_full = np.asarray(fg_im.convert("RGBA"))
    fg_rgba = _tight_rgba_crop(fg_rgba_full)
    orig_h, orig_w = fg_rgba.shape[:2]

    # Sample class-neutral target longest edge ratio in [0.35, 0.65]
    long_ratio = float(rng.uniform(scale_range[0], scale_range[1]))
    target_long = long_ratio * float(max(cw, ch))
    scale_factor = target_long / float(max(orig_w, orig_h))

    new_w = max(8, int(round(orig_w * scale_factor)))
    new_h = max(8, int(round(orig_h * scale_factor)))

    # Keep full vehicle strictly inside canvas with safe 4px margin
    margin = 4
    max_w = cw - 2 * margin
    max_h = ch - 2 * margin
    if new_w > max_w or new_h > max_h:
        clamp = min(max_w / float(new_w), max_h / float(new_h))
        new_w = max(8, int(round(new_w * clamp)))
        new_h = max(8, int(round(new_h * clamp)))
        long_ratio = max(new_w, new_h) / float(max(cw, ch))

    fg_resized = cv2.resize(fg_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_LINEAR)
    fg_rgb = fg_resized[:, :, :3]
    fg_alpha = fg_resized[:, :, 3].astype(np.float32) / 255.0

    # Mild horizontal jitter around background-specific ground anchor (stays inside support region & canvas)
    ax, ay = int(ground_anchor_xy[0]), int(ground_anchor_xy[1])
    jitter_x = int(rng.integers(-12, 13))
    jitter_y = int(rng.integers(-4, 5))
    target_cx = ax + jitter_x
    target_bottom_y = ay + jitter_y
    if replay_placement_anchor is not None:
        # The release records the final clamped anchor. Consume the original jitter
        # draws above so that harmonization and shadow RNG stay in sequence.
        target_cx, target_bottom_y = replay_placement_anchor

    # Clamp paste_x, paste_y so full vehicle remains strictly inside [margin, canvas - margin]
    paste_x = int(np.clip(target_cx - new_w // 2, margin, cw - margin - new_w))
    paste_y = int(np.clip(target_bottom_y - new_h, margin, ch - margin - new_h))
    realized_anchor = [paste_x + new_w // 2, paste_y + new_h]

    # Local background patch for LAB harmonization
    py1 = max(0, paste_y - 8)
    py2 = min(ch, paste_y + new_h + 8)
    px1 = max(0, paste_x - 8)
    px2 = min(cw, paste_x + new_w + 8)
    bg_patch = bg_rgb[py1:py2, px1:px2]

    # Sample mild class-neutral LAB harmonization, alpha feathering, and contact shadow parameters
    lab_s = float(np.clip(lab_strength + rng.uniform(-0.05, 0.05), 0.0, 0.70))
    feather_px = float(rng.uniform(feather_range[0], feather_range[1]))
    shadow_opacity = float(rng.uniform(0.32, 0.52))
    shadow_blur_px = float(rng.uniform(2.5, 5.0))
    shadow_y_offset_px = int(rng.integers(0, 3))

    fg_rgb_harm = _harmonize_lab(fg_rgb, fg_alpha, bg_patch, strength=lab_s)
    fg_alpha_feath = _feather_alpha(fg_alpha, feather_px=feather_px)

    # Place alpha onto full canvas
    alpha_canvas = np.zeros((ch, cw), dtype=np.float32)
    alpha_canvas[paste_y : paste_y + new_h, paste_x : paste_x + new_w] = fg_alpha_feath

    # 1. Contact shadow on background beneath wheel/tire contact points
    bg_shadowed = _render_contact_shadow(
        bg_rgb,
        alpha_canvas,
        paste_x=paste_x,
        paste_y=paste_y,
        fg_w=new_w,
        fg_h=new_h,
        shadow_opacity=shadow_opacity,
        shadow_blur_px=shadow_blur_px,
        shadow_y_offset_px=shadow_y_offset_px,
    )

    # 2. Alpha blend foreground onto shadowed background
    fg_canvas = np.zeros((ch, cw, 3), dtype=np.float32)
    fg_canvas[paste_y : paste_y + new_h, paste_x : paste_x + new_w] = fg_rgb_harm.astype(np.float32)
    comp = fg_canvas * alpha_canvas[:, :, None] + bg_shadowed.astype(np.float32) * (1.0 - alpha_canvas[:, :, None])
    comp_u8 = np.clip(np.round(comp), 0, 255).astype(np.uint8)

    # 3. Identical RGB 256x256 JPEG q90 encoding across ALL groups and splits
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(comp_u8, mode="RGB").save(
        output_path,
        format="JPEG",
        quality=jpeg_quality,
        subsampling=jpeg_subsampling,
        optimize=False,
    )

    mask_area_frac = float((alpha_canvas >= 0.5).sum() / float(cw * ch))
    return {
        "scale": round(long_ratio, 4),
        "norm_bbox_w": round(new_w / float(cw), 4),
        "norm_bbox_h": round(new_h / float(ch), 4),
        "mask_area_frac": round(mask_area_frac, 4),
        "paste_xyxy": [paste_x, paste_y, paste_x + new_w, paste_y + new_h],
        "placement_anchor": realized_anchor,
        "LAB_strength": round(lab_s, 4),
        "shadow_parameters": {
            "opacity": round(shadow_opacity, 4),
            "blur_px": round(shadow_blur_px, 4),
            "y_offset_px": shadow_y_offset_px,
        },
        "alpha_parameters": {"feather_px": round(feather_px, 4)},
        "encoding": {
            "format": "JPEG",
            "color_mode": "RGB",
            "width": cw,
            "height": ch,
            "quality": jpeg_quality,
            "subsampling": jpeg_subsampling,
            "optimize": False,
        },
        "output_sha256": sha256_file(output_path),
        "output_phash": compute_phash64(comp_u8),
    }

def bbox_xywh_to_xyxy(bbox: Sequence[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in bbox[:4]]
    return (x, y, x + w, y + h)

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
