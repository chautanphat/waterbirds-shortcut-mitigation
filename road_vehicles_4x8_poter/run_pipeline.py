#!/usr/bin/env python
"""Road-Vehicles 4x8 Many-to-Many Spurious-Correlation Dataset Pipeline CLI for POTER.

Required execution order (NEON_HANDOFF_RoadVehicles_4x8_POTER.md Section 15):
  python run_pipeline.py preflight --config configs/pipeline.yaml
  python run_pipeline.py inventory --config configs/pipeline.yaml
  python run_pipeline.py split-sources --config configs/pipeline.yaml
  python run_pipeline.py clean-backgrounds --config configs/pipeline.yaml
  python run_pipeline.py matte-foregrounds --config configs/pipeline.yaml
  python run_pipeline.py smoke-test --samples-per-group 5 --config configs/pipeline.yaml
  python run_pipeline.py validate-matrix --config configs/pipeline.yaml
  python run_pipeline.py generate --config configs/pipeline.yaml
  python run_pipeline.py finalize --config configs/pipeline.yaml
  python run_pipeline.py build-reference --config configs/pipeline.yaml
  python run_pipeline.py verify --config configs/pipeline.yaml
  python run_pipeline.py poter-smoke-test --config configs/pipeline.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.poter_adapter import run_poter_smoke_test
from src.stage0_inventory import run_inventory, run_preflight
from src.stage0_split import run_split_sources
from src.stage1_clean_bg import run_clean_backgrounds
from src.stage2_matte_fg import run_matte_foregrounds
from src.stage3_composite import run_generate_candidates, run_smoke_test
from src.stage4_vlm_audit import GeminiVLMAuditor, Qwen25VLMAuditor, run_qa_audit
from src.stage5_finalize import run_finalize
from src.stage6_reference import build_reference_artifacts
from src.utils.config import load_pipeline_config, resolve_path, utc_now_iso, write_csv, write_json
from src.utils.matrix_c import MatrixCValidationError, load_and_validate_matrix_c
from src.verify_dataset import verify_final_dataset

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "pipeline.yaml"


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to configs/pipeline.yaml",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Road-Vehicles 4x8 POTER Dataset Pipeline (v2.0)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Check archive paths, SHA-256, disk space, packages, and Matrix C status.")
    _add_common_args(p_pre)

    p_inv = sub.add_parser("inventory", help="Gate 0: Inspect and validate foreground & background archives.")
    _add_common_args(p_inv)
    p_inv.add_argument("--force", action="store_true", help="Ignore completed checkpoint and re-run.")

    p_sp = sub.add_parser("split-sources", help="Gate 1: Exact/near-dup clustering and leakage-safe 60/16/24 source split.")
    _add_common_args(p_sp)
    p_sp.add_argument("--max-hamming", type=int, default=6, help="64-bit pHash max Hamming distance for near-dup clustering.")
    p_sp.add_argument("--force", action="store_true")

    p_bg = sub.add_parser("clean-backgrounds", help="Gate 2: Clean backgrounds via YOLO11x/YOLOv8x and estimate ground anchors.")
    _add_common_args(p_bg)
    p_bg.add_argument("--force", action="store_true")

    p_fg = sub.add_parser("matte-foregrounds", help="Gate 2: Filter instances (IoA<=0.02) and extract BiRefNet soft alpha mattes.")
    _add_common_args(p_fg)
    p_fg.add_argument("--birefnet-onnx", type=Path, default=None, help="Optional local BiRefNet ONNX checkpoint path.")
    p_fg.add_argument("--force", action="store_true")

    p_sm = sub.add_parser("smoke-test", help="Gate 3: Generate 32-group smoke test (>=5 samples/group) and 4x8 contact sheet.")
    _add_common_args(p_sm)
    p_sm.add_argument("--samples-per-group", type=int, default=5)
    p_sm.add_argument("--split", choices=("train", "val", "test"), default="train")

    p_mat = sub.add_parser("validate-matrix", help="Gate 4: Validate all 32 Matrix C weights & group roles and compute allocation.")
    _add_common_args(p_mat)

    p_gen = sub.add_parser("generate", help="Generate 1.3x candidates across Train/Val/Test (requires Gates 1-4).")
    _add_common_args(p_gen)
    p_gen.add_argument("--force", action="store_true")

    p_qa = sub.add_parser("qa-audit", help="Run deterministic QA and optional VLM audit (default: Qwen2.5-VL-7B-Instruct).")
    _add_common_args(p_qa)
    p_qa.add_argument(
        "--vlm",
        choices=("qwen25vl", "none", "gemini"),
        default="qwen25vl",
        help="VLM QA backend (default: qwen25vl local Qwen2.5-VL-7B-Instruct).",
    )
    p_qa.add_argument(
        "--vlm-model",
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help="Model ID for VLM auditor (default: Qwen/Qwen2.5-VL-7B-Instruct).",
    )
    p_qa.add_argument(
        "--vlm-quant",
        choices=("4bit", "fp16", "bf16"),
        default="4bit",
        help="Quantization for local Qwen2.5-VL-7B (4bit fits single 16GB T4/P100).",
    )
    p_qa.add_argument("--vlm-min-score", type=float, default=3.0, help="Minimum per-criterion VLM score (1-5) before flagging.")
    p_qa.add_argument("--manifest", type=Path, default=None, help="Optional candidate manifest override (e.g. smoke_manifest.parquet).")
    p_qa.add_argument(
        "--approve-external-vlm",
        action="store_true",
        help="Required explicit approval flag if using --vlm gemini.",
    )

    p_fin = sub.add_parser("finalize", help="Gate 5: Deterministically finalize 12,000 accepted composites and 6-col metadata.csv.")
    _add_common_args(p_fin)

    p_ref = sub.add_parser("build-reference", help="Gate 6: Build POTER Reference Set artifacts from Validation split.")
    _add_common_args(p_ref)
    p_ref.add_argument(
        "--mode",
        choices=("standard_spurious", "symmetric_label_noise_balanced"),
        default=None,
        help="Reference protocol mode (default: standard_spurious).",
    )
    p_ref.add_argument(
        "--reference-samples-per-group",
        type=int,
        default=None,
        help="Optional explicit deterministic subsampling cap per selected group.",
    )
    p_ref.add_argument("--seed", type=int, default=None)

    p_ver = sub.add_parser("verify", help="Verify final 12,000-image dataset and POTER reference integrity (Gates 5 & 6).")
    _add_common_args(p_ver)
    p_ver.add_argument("--skip-pixel-scan", action="store_true", help="Skip opening every JPEG during quick metadata check.")

    p_pot = sub.add_parser("poter-smoke-test", help="Gate 7: Run all 10 real POTER integration checks + 32-group WGA.")
    _add_common_args(p_pot)
    p_pot.add_argument("--batch-size", type=int, default=32)
    p_pot.add_argument("--no-pretrained", action="store_true", help="Use random ResNet50 init if offline weights are unavailable.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg, project_root = load_pipeline_config(args.config)

    try:
        cmd = args.command
        if cmd == "preflight":
            result = run_preflight(cfg, project_root)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result["gate0_ready"] else 2

        if cmd == "inventory":
            result = run_inventory(cfg, project_root, force=args.force)

        elif cmd == "split-sources":
            result = run_split_sources(cfg, project_root, near_dup_max_hamming=args.max_hamming, force=args.force)

        elif cmd == "clean-backgrounds":
            result = run_clean_backgrounds(cfg, project_root, force=args.force)

        elif cmd == "matte-foregrounds":
            result = run_matte_foregrounds(cfg, project_root, birefnet_onnx_path=args.birefnet_onnx, force=args.force)

        elif cmd == "smoke-test":
            result = run_smoke_test(
                cfg, project_root, samples_per_group=args.samples_per_group, split_name=args.split
            )

        elif cmd == "validate-matrix":
            matrix_path = resolve_path(project_root, cfg["matrix_c"]["file"])
            roles_csv = project_root / "specs" / "reference_group_roles.csv"
            res = load_and_validate_matrix_c(matrix_path, roles_csv_path=roles_csv)
            write_csv(project_root / "reports" / "matrix_c_allocation.csv", res.cell_report)
            payload = {
                "timestamp_utc": utc_now_iso(),
                "gate4_passed": True,
                "row_summary": res.row_summary,
                "many_to_many_report": res.many_to_many_report,
            }
            write_json(project_root / "reports" / "matrix_c_summary.json", payload)
            result = payload

        elif cmd == "generate":
            result = run_generate_candidates(cfg, project_root, force=args.force)

        elif cmd == "qa-audit":
            vlm_auditor = None
            if args.vlm == "qwen25vl":
                vlm_auditor = Qwen25VLMAuditor(
                    model_id=args.vlm_model,
                    quantization=args.vlm_quant,
                )
            elif args.vlm == "gemini":
                vlm_auditor = GeminiVLMAuditor(
                    model_name=args.vlm_model if "gemini" in args.vlm_model else "gemini-2.5-flash",
                    external_transmission_approved=args.approve_external_vlm,
                )
            result = run_qa_audit(
                cfg,
                project_root,
                manifest_path=args.manifest,
                vlm_auditor=vlm_auditor,
                vlm_min_score=args.vlm_min_score,
            )

        elif cmd == "finalize":
            result = run_finalize(cfg, project_root)

        elif cmd == "build-reference":
            result = build_reference_artifacts(
                cfg,
                project_root,
                mode=args.mode,
                reference_samples_per_group=args.reference_samples_per_group,
                seed=args.seed,
            )

        elif cmd == "verify":
            result = verify_final_dataset(cfg, project_root, check_every_image_pixels=not args.skip_pixel_scan)

        elif cmd == "poter-smoke-test":
            result = run_poter_smoke_test(
                cfg,
                project_root,
                pretrained_backbone=not args.no_pretrained,
                batch_size=args.batch_size,
            )
        else:
            raise ValueError(f"Unknown command: {cmd}")

        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (MatrixCValidationError, ValueError, FileNotFoundError, RuntimeError, PermissionError, ImportError) as exc:
        print(f"[BLOCKED / ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
