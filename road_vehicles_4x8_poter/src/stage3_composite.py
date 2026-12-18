"""Stage 3 & 4 — Identical 256x256 compositing pipeline, 32-group smoke test, and adaptive candidate generation.

Non-negotiable specification rules (Sections 9 and 10):
- ONE identical compositing pipeline and encoding across ALL 32 groups and ALL splits.
- Strictly 256x256 RGB JPEG quality 90 with fixed subsampling (4:2:0, subsampling=2, optimize=False).
- Shared class-neutral foreground scale distribution: longest foreground mask/bbox dimension
  in [0.35, 0.65] of canvas width/height, preserving aspect ratio and keeping full vehicle inside canvas.
- Background-specific ground-contact anchor (NO single fixed global pad_y); wheel/tire bottom edge
  aligned to background ground anchor.
- LAB harmonization strength default 0.35 (class-neutral).
- Subtle alpha feathering 0.5–1.0 output pixels.
- Class-neutral contact shadow beneath wheel/tire contact points.
- Smoke test: >= 5 candidates per group across all 32 groups + 4x8 contact sheet; full generation
  refuses to run until smoke test is reviewed/approved AND Matrix C + group roles are validated.
- Candidate generation: 1.3x oversampling per target cell + deterministic adaptive top-up, strictly
  enforcing reuse caps (FG <= 3/split, BG <= 5/split), zero repeated exact (FG, BG) pairs, and
  zero cross-split or cross-group borrowing.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .utils.config import (
    BACKGROUND_CLASSES,
    EXPECTED_JPEG_SUBSAMPLING,
    EXPECTED_OUTPUT_HEIGHT,
    EXPECTED_OUTPUT_QUALITY,
    EXPECTED_OUTPUT_WIDTH,
    FOREGROUND_CLASSES,
    NUM_BACKGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    NUM_GROUPS,
    SPLIT_NAME_TO_ID,
    CheckpointManager,
    group_id_from_yp,
    record_run_event,
    resolve_path,
    utc_now_iso,
    write_json,
    yp_from_group_id,
)
from .utils.contact_sheets import build_4x8_group_contact_sheet, build_grid_contact_sheet
from .utils.hashing import compute_phash64, sha256_file
from .utils.matrix_c import load_and_validate_matrix_c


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


def _load_clean_pools(project_root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fg_path = project_root / "data" / "work" / "matte_fg" / "foreground_matte_manifest.parquet"
    bg_path = project_root / "data" / "work" / "clean_bg" / "placement_records.parquet"
    if not fg_path.is_file():
        raise FileNotFoundError(
            "Foreground matte manifest not found. Run `python run_pipeline.py matte-foregrounds` first."
        )
    if not bg_path.is_file():
        raise FileNotFoundError(
            "Clean background placement records not found. Run `python run_pipeline.py clean-backgrounds` first."
        )
    fg_df = pd.read_parquet(fg_path)
    bg_df = pd.read_parquet(bg_path)
    if "decision" in fg_df.columns:
        fg_df = fg_df[fg_df["decision"] == "accepted"].reset_index(drop=True)
    return fg_df, bg_df


def run_smoke_test(
    cfg: Mapping[str, Any],
    project_root: Path,
    samples_per_group: int = 5,
    split_name: str = "train",
) -> Dict[str, Any]:
    """Generate the Gate 3 32-group smoke test (>= 5 candidates per group + 4x8 contact sheet)."""
    t0 = time.perf_counter()
    if samples_per_group < 5:
        raise ValueError("Gate 3 requires at least 5 candidates per group (--samples-per-group >= 5).")

    seed = int(cfg["dataset"]["seed"])
    comp_cfg = cfg["compositing"]
    scale_range = tuple(float(v) for v in comp_cfg["shared_long_edge_ratio"])
    lab_strength = float(comp_cfg["lab_harmonization_strength"])
    feather_range = tuple(float(v) for v in comp_cfg["alpha_feather_pixels"])

    fg_df, bg_df = _load_clean_pools(project_root)
    fg_sub = fg_df[fg_df["split_name"] == split_name].reset_index(drop=True)
    bg_sub = bg_df[bg_df["split_name"] == split_name].reset_index(drop=True)

    smoke_dir = project_root / "data" / "work" / "candidates" / "smoke_test"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 3200)

    records: List[Dict[str, Any]] = []
    first_per_group: Dict[int, Optional[Path]] = {}
    missing_pools: List[str] = []

    for y in range(NUM_FOREGROUND_CLASSES):
        fg_pool = fg_sub[fg_sub["y"] == y].sort_values("foreground_instance_id").reset_index(drop=True)
        for place in range(NUM_BACKGROUND_CLASSES):
            gid = group_id_from_yp(y, place)
            bg_pool = bg_sub[bg_sub["place"] == place].sort_values("background_source_id").reset_index(drop=True)
            if fg_pool.empty or bg_pool.empty:
                missing_pools.append(f"g{gid:02d} ({FOREGROUND_CLASSES[y]}/{BACKGROUND_CLASSES[place]})")
                first_per_group[gid] = None
                continue

            pairs_used: Set[Tuple[str, str]] = set()
            fg_order = rng.permutation(len(fg_pool)).tolist()
            bg_order = rng.permutation(len(bg_pool)).tolist()

            produced = 0
            attempt = 0
            max_attempts = samples_per_group * 20
            while produced < samples_per_group and attempt < max_attempts:
                f_row = fg_pool.iloc[fg_order[attempt % len(fg_order)]]
                b_row = bg_pool.iloc[bg_order[(attempt + attempt // max(1, len(fg_order))) % len(bg_order)]]
                attempt += 1
                pair = (str(f_row["foreground_instance_id"]), str(b_row["background_source_id"]))
                if pair in pairs_used and len(fg_pool) * len(bg_pool) >= samples_per_group:
                    continue
                pairs_used.add(pair)

                cand_id = f"smoke_g{gid:02d}_{produced:03d}"
                out_path = smoke_dir / f"{y}_{place}" / f"{cand_id}.jpg"
                cand_seed = int(seed + gid * 10000 + produced)
                tel = composite_single_image(
                    fg_rgba_path=Path(f_row["matte_path"]),
                    bg_path=Path(b_row["clean_image_path"]),
                    ground_anchor_xy=(int(b_row["ground_anchor_x"]), int(b_row["ground_anchor_y"])),
                    output_path=out_path,
                    rng=np.random.default_rng(cand_seed),
                    scale_range=scale_range,
                    lab_strength=lab_strength,
                    feather_range=feather_range,
                )
                if produced == 0:
                    first_per_group[gid] = out_path

                records.append(
                    {
                        "candidate_id": cand_id,
                        "split": split_name,
                        "split_id": SPLIT_NAME_TO_ID[split_name],
                        "y": y,
                        "class_name": FOREGROUND_CLASSES[y],
                        "place": place,
                        "background_name": BACKGROUND_CLASSES[place],
                        "group_id": gid,
                        "foreground_source_image_id": str(f_row["source_image_id"]),
                        "foreground_instance_id": str(f_row["foreground_instance_id"]),
                        "background_source_id": str(b_row["background_source_id"]),
                        "place_filename": str(b_row["place_filename"]),
                        "matte_path": str(f_row["matte_path"]),
                        "background_path": str(b_row["clean_image_path"]),
                        "scale": tel["scale"],
                        "norm_bbox_w": tel["norm_bbox_w"],
                        "norm_bbox_h": tel["norm_bbox_h"],
                        "mask_area_frac": tel["mask_area_frac"],
                        "placement_anchor": json.dumps(tel["placement_anchor"]),
                        "LAB_strength": tel["LAB_strength"],
                        "shadow_parameters": json.dumps(tel["shadow_parameters"]),
                        "alpha_parameters": json.dumps(tel["alpha_parameters"]),
                        "seed": cand_seed,
                        "output_path": str(out_path.resolve()),
                        "output_sha256": tel["output_sha256"],
                        "output_phash": tel["output_phash"],
                    }
                )
                produced += 1

    if missing_pools:
        raise RuntimeError(
            f"Gate 3 smoke test incomplete: empty FG or BG pool for groups {missing_pools}."
        )

    manifest_df = pd.DataFrame(records)
    manifest_path = smoke_dir / "smoke_manifest.parquet"
    manifest_df.to_parquet(manifest_path, index=False)

    sheet_4x8 = project_root / "reports" / "contact_sheets" / "smoke_test_4x8.jpg"
    build_4x8_group_contact_sheet(first_per_group, sheet_4x8)

    # Full 5-per-group contact sheet (160 tiles)
    full_sheet = project_root / "reports" / "contact_sheets" / "smoke_test_all_candidates.jpg"
    build_grid_contact_sheet(
        [(r["output_path"], f"g{r['group_id']:02d}:{r['class_name'][:3]}/{r['background_name'][:6]}") for r in records],
        output_path=full_sheet,
        cols=samples_per_group * 2,
        tile_size=(128, 128),
        title=f"32-Group Smoke Test ({len(records)} candidates, {samples_per_group}/group)",
    )

    # Class-wise scale neutrality check
    class_scale_stats = {
        c: {
            "mean_scale": round(float(manifest_df.loc[manifest_df["class_name"] == c, "scale"].mean()), 4),
            "std_scale": round(float(manifest_df.loc[manifest_df["class_name"] == c, "scale"].std()), 4),
            "mean_mask_area_frac": round(
                float(manifest_df.loc[manifest_df["class_name"] == c, "mask_area_frac"].mean()), 4
            ),
        }
        for c in FOREGROUND_CLASSES
    }

    summary = {
        "timestamp_utc": utc_now_iso(),
        "samples_per_group_requested": samples_per_group,
        "total_candidates": len(records),
        "groups_covered": int(manifest_df["group_id"].nunique()),
        "same_pipeline_all_groups": True,
        "class_scale_neutrality": class_scale_stats,
        "contact_sheet_4x8": str(sheet_4x8),
        "contact_sheet_all": str(full_sheet),
        "manifest_path": str(manifest_path),
        "approval_required_before_full_generate": True,
    }
    write_json(project_root / "reports" / "smoke_test_summary.json", summary)

    approval_path = project_root / "reports" / "smoke_test_approval.json"
    if not approval_path.is_file():
        write_json(
            approval_path,
            {
                "approved": False,
                "reviewer": None,
                "reviewed_at_utc": None,
                "contact_sheet_4x8": str(sheet_4x8),
                "notes": "Inspect reports/contact_sheets/smoke_test_4x8.jpg and set approved=true once Gate 3 passes.",
            },
        )

    CheckpointManager(project_root).save(
        "stage3_smoke_test",
        {"status": "completed", "total_candidates": len(records), "groups_covered": summary["groups_covered"]},
    )
    record_run_event(
        project_root,
        stage="smoke-test",
        status="completed",
        seed=seed,
        params={"samples_per_group": samples_per_group, "split": split_name},
        runtime_sec=time.perf_counter() - t0,
        details={"total_candidates": len(records), "groups_covered": summary["groups_covered"]},
    )
    return summary


def generate_candidates_for_split(
    split_name: str,
    group_targets: Mapping[int, int],
    fg_pool_split: pd.DataFrame,
    bg_pool_split: pd.DataFrame,
    output_dir: Path,
    cfg: Mapping[str, Any],
    existing_manifest: Optional[pd.DataFrame] = None,
    oversample_multiplier: float = 1.3,
    top_up_deficits: Optional[Mapping[int, int]] = None,
) -> pd.DataFrame:
    """Deterministically generate candidates for one split respecting reuse caps & unique pairs.

    - Enforces:
      * FG instance reuse <= max_fg_reuse across the ENTIRE split
      * BG image reuse <= max_bg_reuse across the ENTIRE split
      * Exact (foreground_instance_id, background_source_id) pair NEVER repeated
      * Only sources assigned to `split_name` are ever used
    - Resumable: preserves `existing_manifest` rows and only tops up missing cells.
    - Note on oversampling vs reuse caps:
      The 1.3x candidate buffer is bounded by feasible pair/reuse capacity; we track
      realized reuse on candidates AND enforce the exact cap during finalization, while
      also never exceeding reuse_cap_for_generation = cap for exact 1x target, or reporting
      explicitly if a cell cannot reach its required 1.0x target under strict caps.
    """
    seed = int(cfg["dataset"]["seed"])
    max_fg_reuse = int(cfg["source_reuse"]["max_foreground_instance_reuse_per_split"])
    max_bg_reuse = int(cfg["source_reuse"]["max_background_image_reuse_per_split"])
    comp_cfg = cfg["compositing"]
    scale_range = tuple(float(v) for v in comp_cfg["shared_long_edge_ratio"])
    lab_strength = float(comp_cfg["lab_harmonization_strength"])
    feather_range = tuple(float(v) for v in comp_cfg["alpha_feather_pixels"])

    records: List[Dict[str, Any]] = []
    used_pairs: Set[Tuple[str, str]] = set()
    fg_use_count: Dict[str, int] = {}
    bg_use_count: Dict[str, int] = {}
    existing_by_group: Dict[int, int] = {g: 0 for g in range(NUM_GROUPS)}

    if existing_manifest is not None and not existing_manifest.empty:
        sub_ex = existing_manifest[existing_manifest["split"] == split_name]
        for r in sub_ex.to_dict(orient="records"):
            records.append(r)
            fid = str(r["foreground_instance_id"])
            bid = str(r["background_source_id"])
            used_pairs.add((fid, bid))
            fg_use_count[fid] = fg_use_count.get(fid, 0) + 1
            bg_use_count[bid] = bg_use_count.get(bid, 0) + 1
            existing_by_group[int(r["group_id"])] += 1

    # Candidate generation reuse allowance: allow generating up to ceil(cap * oversample_multiplier)
    # candidates per source ONLY for QA buffer, while Stage 5 Finalize STRICTLY enforces <= cap
    # on the final accepted dataset. If strict_candidate_cap is needed, primary 1.0x pass stays <= cap!
    split_id = SPLIT_NAME_TO_ID[split_name]
    shortages: List[str] = []

    # Organize pools by class/place deterministically
    fg_by_y: Dict[int, List[Dict[str, Any]]] = {}
    for y in range(NUM_FOREGROUND_CLASSES):
        fg_by_y[y] = (
            fg_pool_split[fg_pool_split["y"] == y]
            .sort_values("foreground_instance_id")
            .to_dict(orient="records")
        )
    bg_by_place: Dict[int, List[Dict[str, Any]]] = {}
    for place in range(NUM_BACKGROUND_CLASSES):
        bg_by_place[place] = (
            bg_pool_split[bg_pool_split["place"] == place]
            .sort_values("background_source_id")
            .to_dict(orient="records")
        )

    # First pass satisfies exact 1.0x required target strictly within (max_fg_reuse, max_bg_reuse);
    # Second pass adds up to oversample_multiplier buffer (or top_up_deficits) without repeating pairs.
    for pass_idx, pass_mode in enumerate(("core_strict_cap", "buffer_top_up")):
        if top_up_deficits is not None and pass_mode == "core_strict_cap":
            continue

        fg_cap = max_fg_reuse if pass_mode == "core_strict_cap" else math.ceil(max_fg_reuse * oversample_multiplier)
        bg_cap = max_bg_reuse if pass_mode == "core_strict_cap" else math.ceil(max_bg_reuse * oversample_multiplier)

        # Deterministic group order: process largest targets first to avoid greedy starvation
        group_order = sorted(range(NUM_GROUPS), key=lambda g: (-int(group_targets.get(g, 0)), g))
        for gid in group_order:
            y, place = yp_from_group_id(gid)
            base_target = int(group_targets.get(gid, 0))
            if top_up_deficits is not None:
                want_total = existing_by_group[gid] + int(top_up_deficits.get(gid, 0))
            elif pass_mode == "core_strict_cap":
                want_total = base_target
            else:
                want_total = int(math.ceil(base_target * oversample_multiplier))

            need = want_total - existing_by_group[gid]
            if need <= 0:
                continue

            fgs = fg_by_y[y]
            bgs = bg_by_place[place]
            rng_pair = np.random.default_rng(seed + split_id * 100000 + gid * 100 + pass_idx)

            produced = 0
            while produced < need:
                # Choose least-used eligible FG and BG (with deterministic seeded tie-breaking)
                elig_fg = [f for f in fgs if fg_use_count.get(str(f["foreground_instance_id"]), 0) < fg_cap]
                elig_bg = [b for b in bgs if bg_use_count.get(str(b["background_source_id"]), 0) < bg_cap]
                if not elig_fg or not elig_bg:
                    break

                # Sort by usage ascending + random tie-break
                fg_noise = rng_pair.random(len(elig_fg))
                bg_noise = rng_pair.random(len(elig_bg))
                elig_fg_ord = sorted(
                    range(len(elig_fg)),
                    key=lambda i: (fg_use_count.get(str(elig_fg[i]["foreground_instance_id"]), 0), float(fg_noise[i])),
                )
                elig_bg_ord = sorted(
                    range(len(elig_bg)),
                    key=lambda i: (bg_use_count.get(str(elig_bg[i]["background_source_id"]), 0), float(bg_noise[i])),
                )

                chosen_pair = None
                for fi in elig_fg_ord[:32]:
                    f_row = elig_fg[fi]
                    fid = str(f_row["foreground_instance_id"])
                    for bi in elig_bg_ord[:32]:
                        b_row = elig_bg[bi]
                        bid = str(b_row["background_source_id"])
                        if (fid, bid) not in used_pairs:
                            chosen_pair = (f_row, b_row)
                            break
                    if chosen_pair is not None:
                        break

                if chosen_pair is None:
                    break

                f_row, b_row = chosen_pair
                fid = str(f_row["foreground_instance_id"])
                bid = str(b_row["background_source_id"])
                seq_num = existing_by_group[gid]
                cand_id = f"{split_name}_g{gid:02d}_{seq_num:05d}"
                out_path = output_dir / split_name / f"{y}_{place}" / f"{cand_id}.jpg"
                cand_seed = int(seed + split_id * 1_000_000 + gid * 10_000 + seq_num)

                tel = composite_single_image(
                    fg_rgba_path=Path(f_row["matte_path"]),
                    bg_path=Path(b_row["clean_image_path"]),
                    ground_anchor_xy=(int(b_row["ground_anchor_x"]), int(b_row["ground_anchor_y"])),
                    output_path=out_path,
                    rng=np.random.default_rng(cand_seed),
                    scale_range=scale_range,
                    lab_strength=lab_strength,
                    feather_range=feather_range,
                )

                used_pairs.add((fid, bid))
                fg_use_count[fid] = fg_use_count.get(fid, 0) + 1
                bg_use_count[bid] = bg_use_count.get(bid, 0) + 1
                existing_by_group[gid] += 1
                produced += 1

                records.append(
                    {
                        "candidate_id": cand_id,
                        "split": split_name,
                        "split_id": split_id,
                        "y": y,
                        "class_name": FOREGROUND_CLASSES[y],
                        "place": place,
                        "background_name": BACKGROUND_CLASSES[place],
                        "group_id": gid,
                        "foreground_source_image_id": str(f_row["source_image_id"]),
                        "foreground_instance_id": fid,
                        "background_source_id": bid,
                        "place_filename": str(b_row["place_filename"]),
                        "matte_path": str(f_row["matte_path"]),
                        "background_path": str(b_row["clean_image_path"]),
                        "scale": tel["scale"],
                        "norm_bbox_w": tel["norm_bbox_w"],
                        "norm_bbox_h": tel["norm_bbox_h"],
                        "mask_area_frac": tel["mask_area_frac"],
                        "placement_anchor": json.dumps(tel["placement_anchor"]),
                        "LAB_strength": tel["LAB_strength"],
                        "shadow_parameters": json.dumps(tel["shadow_parameters"]),
                        "alpha_parameters": json.dumps(tel["alpha_parameters"]),
                        "seed": cand_seed,
                        "output_path": str(out_path.resolve()),
                        "output_sha256": tel["output_sha256"],
                        "output_phash": tel["output_phash"],
                    }
                )

            if pass_mode == "core_strict_cap" and existing_by_group[gid] < base_target:
                shortages.append(
                    f"Split '{split_name}' group {gid} ({FOREGROUND_CLASSES[y]}/{BACKGROUND_CLASSES[place]}): "
                    f"generated {existing_by_group[gid]} < required {base_target} under strict reuse caps "
                    f"(fg<={max_fg_reuse}, bg<={max_bg_reuse})."
                )

    if shortages:
        raise RuntimeError(
            "Candidate generation cannot satisfy required cell targets without violating reuse/split constraints:\n- "
            + "\n- ".join(shortages)
        )

    return pd.DataFrame(records)


def run_generate_candidates(
    cfg: Mapping[str, Any],
    project_root: Path,
    require_smoke_approval: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Run full candidate generation across Train/Val/Test after Gate 3 & Gate 4 pass."""
    t0 = time.perf_counter()
    seed = int(cfg["dataset"]["seed"])

    # Gate 3 check: 32-group smoke test must have been reviewed and approved
    if require_smoke_approval:
        approval_path = project_root / "reports" / "smoke_test_approval.json"
        if not approval_path.is_file():
            raise RuntimeError(
                "Refusing to run full generation: 32-group smoke test has not been run yet. "
                "Run `python run_pipeline.py smoke-test --samples-per-group 5` first."
            )
        approval = json.loads(approval_path.read_text(encoding="utf-8"))
        if not approval.get("approved", False):
            raise RuntimeError(
                "Refusing to run full generation: 32-group smoke test has not been approved in "
                f"{approval_path}."
            )

    # Gate 4 check: Matrix C weights & group roles must be complete and valid
    matrix_path = resolve_path(project_root, cfg["matrix_c"]["file"])
    roles_csv_path = project_root / "specs" / "reference_group_roles.csv"
    matrix_res = load_and_validate_matrix_c(matrix_path, roles_csv_path=roles_csv_path)

    # Gate 1 leakage check must have passed
    leak_path = project_root / "reports" / "leakage_check.json"
    if not leak_path.is_file() or not json.loads(leak_path.read_text(encoding="utf-8")).get("passed", False):
        raise RuntimeError("Refusing to run full generation: Gate 1 leakage_check.json missing or failed.")

    fg_df, bg_df = _load_clean_pools(project_root)
    cand_dir = project_root / "data" / "work" / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cand_dir / "candidate_manifest.parquet"
    existing = pd.read_parquet(manifest_path) if (not force and manifest_path.is_file()) else None
    oversample = float(cfg["generation"].get("initial_candidate_multiplier", 1.3))

    split_targets = {
        "train": {
            group_id_from_yp(y, b): int(matrix_res.train_counts[y, b])
            for y in range(NUM_FOREGROUND_CLASSES)
            for b in range(NUM_BACKGROUND_CLASSES)
        },
        "val": {
            group_id_from_yp(y, b): int(matrix_res.val_counts[y, b])
            for y in range(NUM_FOREGROUND_CLASSES)
            for b in range(NUM_BACKGROUND_CLASSES)
        },
        "test": {
            group_id_from_yp(y, b): int(matrix_res.test_counts[y, b])
            for y in range(NUM_FOREGROUND_CLASSES)
            for b in range(NUM_BACKGROUND_CLASSES)
        },
    }

    split_frames: List[pd.DataFrame] = []
    for sp in ("train", "val", "test"):
        df_sp = generate_candidates_for_split(
            split_name=sp,
            group_targets=split_targets[sp],
            fg_pool_split=fg_df[fg_df["split_name"] == sp].reset_index(drop=True),
            bg_pool_split=bg_df[bg_df["split_name"] == sp].reset_index(drop=True),
            output_dir=cand_dir,
            cfg=cfg,
            existing_manifest=existing,
            oversample_multiplier=oversample,
        )
        split_frames.append(df_sp)

    full_df = pd.concat(split_frames, ignore_index=True)
    full_df.to_parquet(manifest_path, index=False)

    summary = {
        "timestamp_utc": utc_now_iso(),
        "oversample_multiplier": oversample,
        "total_candidates": int(len(full_df)),
        "by_split": {sp: int((full_df["split"] == sp).sum()) for sp in ("train", "val", "test")},
        "manifest_path": str(manifest_path),
    }
    write_json(project_root / "reports" / "candidate_generation_summary.json", summary)

    CheckpointManager(project_root).save(
        "stage3_generate",
        {"status": "completed", "total_candidates": len(full_df)},
    )
    record_run_event(
        project_root,
        stage="generate",
        status="completed",
        seed=seed,
        params={"oversample_multiplier": oversample},
        runtime_sec=time.perf_counter() - t0,
        details=summary["by_split"],
    )
    return summary
