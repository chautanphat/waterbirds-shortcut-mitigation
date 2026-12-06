"""Stage 5 — Automated deterministic QA, optional pluggable VLM audit, and rejection galleries.

Specification rules (Section 11):
- Combines deterministic automated checks, optional pluggable VLM assistance, and human review.
- VLM is NEVER the sole acceptance authority.
- Optional pluggable VLM supports:
  * local Qwen2.5-VL;
  * Gemini API (ONLY with explicit user-provided credentials AND explicit user approval flag
    before sending any images externally).
- Append-only JSONL audit log recording model/version, prompt version, scores, and decision.
- Generates rejection galleries and QA summary reports.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .utils.config import (
    EXPECTED_OUTPUT_HEIGHT,
    EXPECTED_OUTPUT_WIDTH,
    FOREGROUND_CLASSES,
    SPLIT_NAME_TO_ID,
    append_jsonl,
    group_id_from_yp,
    record_run_event,
    utc_now_iso,
    write_csv,
    write_json,
)
from .utils.contact_sheets import build_grid_contact_sheet

VLM_PROMPT_VERSION = "rv4x8_vlm_qa_v1.0"
VLM_AUDIT_DIMENSIONS = (
    "foreground_class_match",
    "scene_plausibility",
    "contact_and_placement",
    "boundary_quality",
    "vehicle_completeness",
    "no_extra_vehicles",
    "overall_realism",
)


def parse_vlm_json_response(raw_text: str) -> Dict[str, Any]:
    """Robustly parse JSON object from VLM output (handles code fences & extra text).

    If parsing fails, flags the image for human review rather than crashing a long batch run.
    """
    text = raw_text.strip()
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            cand = part.strip()
            if cand.lower().startswith("json"):
                cand = cand[4:].strip()
            if cand.startswith("{") and "}" in cand:
                text = cand
                break
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {
            "parse_error": "no_json_object_found",
            "raw_excerpt": raw_text[:200],
            "flag_for_human_review": True,
        }
    try:
        parsed = json.loads(text[start : end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("top_level_not_dict")
        return parsed
    except Exception as exc:
        return {
            "parse_error": f"{type(exc).__name__}: {exc}",
            "raw_excerpt": raw_text[:200],
            "flag_for_human_review": True,
        }


def build_vlm_qa_prompt(expected_fg: str, expected_bg: str) -> str:
    return (
        f"You are auditing a 256x256 synthetic composite image expected to contain a single "
        f"'{expected_fg}' placed naturally on a '{expected_bg}' background.\n"
        f"Score each criterion from 1 (severe defect) to 5 (clean & realistic):\n"
        f"- foreground_class_match: Is the main vehicle clearly a '{expected_fg}'?\n"
        f"- scene_plausibility: Does the background match '{expected_bg}'?\n"
        f"- contact_and_placement: Do the wheels/tires rest plausibly on the ground (not floating)?\n"
        f"- boundary_quality: Clean alpha edges without severe halos, cutouts, or background bleed?\n"
        f"- vehicle_completeness: Full vehicle intact (no chopped wheels/frame/missing major parts)?\n"
        f"- no_extra_vehicles: No leftover/unintended extra cars, motorcycles, buses, trucks, or bicycles?\n"
        f"- overall_realism: Overall composite visual quality.\n"
        f"Respond ONLY with a valid JSON object containing integer keys "
        f"{list(VLM_AUDIT_DIMENSIONS)}, boolean 'flag_for_human_review', and short string 'brief_note'."
    )


class PluggableVLMAuditor:
    """Base interface for optional VLM audit (Qwen2.5-VL local or opt-in Gemini API)."""

    model_version: str = "deterministic_only"
    prompt_version: str = VLM_PROMPT_VERSION

    def score_image(self, image_path: Path, expected_fg: str, expected_bg: str) -> Dict[str, Any]:
        raise NotImplementedError


class Qwen25VLMAuditor(PluggableVLMAuditor):
    """Local Qwen2.5-VL-7B-Instruct auditor optimized for Kaggle GPU (T4 / P100).

    Uses 4-bit NF4 quantization by default (~6.5 GB VRAM) and caps visual token pixels
    to 256x256 so inference stays fast and memory-safe on a single 16 GB GPU.
    Requires `transformers >= 4.49.0`, `accelerate`, and `bitsandbytes` (for 4bit).
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        quantization: str = "4bit",
        max_new_tokens: int = 192,
        device_map: str = "auto",
    ):
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Qwen2.5-VL requires transformers >= 4.49.0. "
                "Install/upgrade with: pip install -U 'transformers>=4.49.0' accelerate bitsandbytes qwen-vl-utils"
            ) from exc

        self.model_id = model_id
        self.quantization = quantization
        self.max_new_tokens = int(max_new_tokens)
        self.model_version = f"qwen25vl:{model_id}:{quantization}"

        load_kwargs: Dict[str, Any] = {"device_map": device_map}
        if quantization == "4bit":
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        elif quantization == "fp16":
            load_kwargs["torch_dtype"] = torch.float16
        elif quantization == "bf16":
            load_kwargs["torch_dtype"] = torch.bfloat16
        else:
            raise ValueError(f"Unsupported quantization '{quantization}'; choose from 4bit, fp16, bf16.")

        # Cap pixel budget to native 256x256 (multiple of 28x28 patch grid -> fast visual encoding)
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=256 * 256,
            max_pixels=256 * 256,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
        self.model.eval()

    def score_image(self, image_path: Path, expected_fg: str, expected_bg: str) -> Dict[str, Any]:
        import torch

        prompt = build_vlm_qa_prompt(expected_fg, expected_bg)
        with Image.open(image_path) as im:
            rgb_img = im.convert("RGB")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[rgb_img],
            padding=True,
            return_tensors="pt",
        )
        target_device = next(self.model.parameters()).device
        inputs = {k: v.to(target_device) for k, v in inputs.items()}

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        out_text = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return parse_vlm_json_response(out_text)


class GeminiVLMAuditor(PluggableVLMAuditor):
    """Gemini API VLM auditor that refuses to transmit images without explicit user approval."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        external_transmission_approved: bool = False,
    ):
        if not external_transmission_approved:
            raise PermissionError(
                "Gemini API VLM audit refused: explicit user approval "
                "(external_transmission_approved=True) is required before sending images externally."
            )
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("Gemini API key missing (set GEMINI_API_KEY or pass api_key).")
        self.model_version = f"gemini:{model_name}"
        self.model_name = model_name

    def score_image(self, image_path: Path, expected_fg: str, expected_bg: str) -> Dict[str, Any]:
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model_name)
        prompt = build_vlm_qa_prompt(expected_fg, expected_bg)
        with Image.open(image_path) as im:
            resp = model.generate_content([prompt, im])
        return parse_vlm_json_response(resp.text)


def run_deterministic_checks_on_candidate(
    row: Mapping[str, Any],
    fg_split_lookup: Mapping[str, str],
    bg_split_lookup: Mapping[str, str],
    seen_hashes: set,
    scale_range: Tuple[float, float] = (0.35, 0.65),
) -> Tuple[bool, List[str]]:
    """Run all deterministic automated QA checks from Section 11 on a single candidate."""
    reasons: List[str] = []
    out_path = Path(str(row["output_path"]))
    if not out_path.is_file():
        return False, ["missing_output_file"]

    # 1. Output dimensions, format, color mode
    try:
        with Image.open(out_path) as im:
            im.load()
            w, h = im.size
            fmt = (im.format or "").upper()
            mode = im.mode
    except Exception as exc:
        return False, [f"unreadable_jpeg:{type(exc).__name__}"]

    if (w, h) != (EXPECTED_OUTPUT_WIDTH, EXPECTED_OUTPUT_HEIGHT):
        reasons.append(f"invalid_dimensions:{w}x{h}")
    if fmt != "JPEG":
        reasons.append(f"invalid_format:{fmt}")
    if mode != "RGB":
        reasons.append(f"invalid_color_mode:{mode}")

    # 2. Label and group_id agreement
    y = int(row["y"])
    place = int(row["place"])
    gid = int(row["group_id"])
    if group_id_from_yp(y, place) != gid:
        reasons.append(f"group_id_mismatch:{gid}!={y}*8+{place}")
    if str(row["class_name"]) != FOREGROUND_CLASSES[y]:
        reasons.append("class_name_mismatch")

    # 3. Source provenance and split correctness
    sp = str(row["split"])
    fid = str(row["foreground_instance_id"])
    bid = str(row["background_source_id"])
    if fg_split_lookup and fg_split_lookup.get(fid) != sp:
        reasons.append(f"fg_split_mismatch:{fg_split_lookup.get(fid)}!={sp}")
    if bg_split_lookup and bg_split_lookup.get(bid) != sp:
        reasons.append(f"bg_split_mismatch:{bg_split_lookup.get(bid)}!={sp}")

    # 4. Plausible scale and foreground completeness/bounds
    scale = float(row.get("scale", 0.0))
    if not (scale_range[0] - 0.02 <= scale <= scale_range[1] + 0.02):
        reasons.append(f"scale_out_of_range:{scale:.3f}")
    mask_area_frac = float(row.get("mask_area_frac", 0.0))
    if mask_area_frac < 0.02 or mask_area_frac > 0.65:
        reasons.append(f"mask_area_frac_anomalous:{mask_area_frac:.4f}")

    # 5. Ground contact anchor within lower support band
    anchor = row.get("placement_anchor")
    if isinstance(anchor, str):
        anchor = json.loads(anchor)
    if isinstance(anchor, (list, tuple)) and len(anchor) == 2:
        ax, ay = float(anchor[0]), float(anchor[1])
        if not (4 <= ax <= EXPECTED_OUTPUT_WIDTH - 4 and int(0.45 * EXPECTED_OUTPUT_HEIGHT) <= ay <= EXPECTED_OUTPUT_HEIGHT):
            reasons.append(f"implausible_ground_contact:{ax:.1f},{ay:.1f}")

    # 6. Exact duplicate composite check
    out_sha = str(row.get("output_sha256", ""))
    if out_sha and out_sha in seen_hashes:
        reasons.append("duplicate_composite_sha256")
    elif out_sha:
        seen_hashes.add(out_sha)

    return len(reasons) == 0, reasons


def run_qa_audit(
    cfg: Mapping[str, Any],
    project_root: Path,
    manifest_path: Optional[Path] = None,
    vlm_auditor: Optional[PluggableVLMAuditor] = None,
    vlm_min_score: float = 3.0,
) -> Dict[str, Any]:
    """Run deterministic QA + optional pluggable VLM audit with append-only JSONL logging."""
    t0 = time.perf_counter()
    seed = int(cfg["dataset"]["seed"])
    scale_range = tuple(float(v) for v in cfg["compositing"]["shared_long_edge_ratio"])

    if manifest_path is None:
        manifest_path = project_root / "data" / "work" / "candidates" / "candidate_manifest.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Candidate manifest not found: {manifest_path}")
    cand_df = pd.read_parquet(manifest_path)

    # Load source split provenance lookups
    fg_splits_p = project_root / "data" / "work" / "splits" / "foreground_splits.parquet"
    bg_splits_p = project_root / "data" / "work" / "splits" / "background_splits.parquet"
    fg_split_lookup: Dict[str, str] = {}
    bg_split_lookup: Dict[str, str] = {}
    if fg_splits_p.is_file():
        fgs = pd.read_parquet(fg_splits_p)
        fg_split_lookup = dict(zip(fgs["foreground_instance_id"].astype(str), fgs["split_name"].astype(str)))
    if bg_splits_p.is_file():
        bgs = pd.read_parquet(bg_splits_p)
        bg_split_lookup = dict(zip(bgs["background_source_id"].astype(str), bgs["split_name"].astype(str)))

    audit_log_path = project_root / "data" / "work" / "vlm_audit" / "audit_log.jsonl"
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    target_model_ver = (
        getattr(vlm_auditor, "model_version", type(vlm_auditor).__name__)
        if vlm_auditor is not None
        else "deterministic_only"
    )

    # Load already-audited candidate IDs for the SAME model version (append-only resumability)
    existing_audit: Dict[str, Dict[str, Any]] = {}
    if audit_log_path.is_file():
        with audit_log_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("model_version") == target_model_ver:
                        existing_audit[rec["candidate_id"]] = rec

    seen_hashes: set = set()
    qa_rows: List[Dict[str, Any]] = []
    rejected_for_gallery: List[Tuple[str, str]] = []

    for row in tqdm(cand_df.to_dict(orient="records"), desc="QA Audit", disable=(vlm_auditor is None)):
        cid = str(row["candidate_id"])
        if cid in existing_audit:
            prev = existing_audit[cid]
            if prev.get("output_sha256"):
                seen_hashes.add(prev["output_sha256"])
            qa_rows.append(prev)
            if prev["decision"] != "accepted":
                rejected_for_gallery.append((str(row["output_path"]), f"{cid}:{prev['rejection_reason'][:18]}"))
            continue

        det_ok, det_reasons = run_deterministic_checks_on_candidate(
            row, fg_split_lookup, bg_split_lookup, seen_hashes, scale_range=scale_range
        )
        vlm_scores: Dict[str, Any] = {}
        vlm_flag = False
        model_ver = "deterministic_only"
        prompt_ver = VLM_PROMPT_VERSION

        if det_ok and vlm_auditor is not None:
            model_ver = getattr(vlm_auditor, "model_version", type(vlm_auditor).__name__)
            prompt_ver = getattr(vlm_auditor, "prompt_version", VLM_PROMPT_VERSION)
            vlm_scores = vlm_auditor.score_image(
                Path(str(row["output_path"])),
                expected_fg=str(row["class_name"]),
                expected_bg=str(row["background_name"]),
            )
            numeric_vals = [float(vlm_scores[k]) for k in VLM_AUDIT_DIMENSIONS if k in vlm_scores]
            if (numeric_vals and min(numeric_vals) < vlm_min_score) or bool(vlm_scores.get("flag_for_human_review", False)):
                vlm_flag = True

        # VLM alone flags for human review or rejection — deterministic checks are mandatory
        if not det_ok:
            decision = "rejected"
            reason = ";".join(det_reasons)
        elif vlm_flag:
            decision = "needs_human_review"
            reason = "vlm_flagged_borderline"
        else:
            decision = "accepted"
            reason = ""

        audit_rec = {
            "timestamp_utc": utc_now_iso(),
            "candidate_id": cid,
            "split": str(row["split"]),
            "group_id": int(row["group_id"]),
            "y": int(row["y"]),
            "place": int(row["place"]),
            "output_path": str(row["output_path"]),
            "output_sha256": str(row.get("output_sha256", "")),
            "model_version": model_ver,
            "prompt_version": prompt_ver,
            "deterministic_passed": det_ok,
            "deterministic_reasons": det_reasons,
            "vlm_scores": vlm_scores,
            "decision": decision,
            "rejection_reason": reason,
        }
        append_jsonl(audit_log_path, audit_rec)
        qa_rows.append(audit_rec)
        if decision != "accepted":
            rejected_for_gallery.append((str(row["output_path"]), f"{cid}:{reason[:18]}"))

    qa_df = pd.DataFrame(qa_rows)
    qa_parquet = project_root / "data" / "work" / "vlm_audit" / "qa_decisions.parquet"
    if not qa_df.empty:
        qa_df_out = qa_df.copy()
        qa_df_out["vlm_scores_json"] = qa_df_out["vlm_scores"].apply(json.dumps)
        qa_df_out["deterministic_reasons_json"] = qa_df_out["deterministic_reasons"].apply(json.dumps)
        qa_df_out = qa_df_out.drop(columns=["vlm_scores", "deterministic_reasons"])
        qa_df_out.to_parquet(qa_parquet, index=False)
    else:
        qa_df.to_parquet(qa_parquet, index=False)

    gallery_path = project_root / "reports" / "contact_sheets" / "rejection_gallery.jpg"
    if rejected_for_gallery:
        build_grid_contact_sheet(
            rejected_for_gallery[:80],
            output_path=gallery_path,
            cols=8,
            tile_size=(128, 128),
            title=f"QA Rejection / Borderline Gallery ({len(rejected_for_gallery)} total)",
        )

    summary = {
        "timestamp_utc": utc_now_iso(),
        "total_audited": len(qa_rows),
        "accepted": int((qa_df["decision"] == "accepted").sum()) if not qa_df.empty else 0,
        "rejected": int((qa_df["decision"] == "rejected").sum()) if not qa_df.empty else 0,
        "needs_human_review": int((qa_df["decision"] == "needs_human_review").sum()) if not qa_df.empty else 0,
        "audit_log_jsonl": str(audit_log_path),
        "qa_decisions_parquet": str(qa_parquet),
        "rejection_gallery": str(gallery_path) if rejected_for_gallery else None,
    }
    write_json(project_root / "reports" / "qa_audit_summary.json", summary)
    record_run_event(
        project_root,
        stage="qa-audit",
        status="completed",
        seed=seed,
        runtime_sec=time.perf_counter() - t0,
        details={"accepted": summary["accepted"], "rejected": summary["rejected"], "needs_human_review": summary["needs_human_review"]},
    )
    return summary
