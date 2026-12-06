"""Configuration loading, canonical taxonomy, atomic I/O, checkpoints, and run logging."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

FOREGROUND_CLASSES: Tuple[str, ...] = ("car", "motorcycle", "truck", "bicycle")
FOREGROUND_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(FOREGROUND_CLASSES)}
ID_TO_FOREGROUND: Dict[int, str] = {idx: name for idx, name in enumerate(FOREGROUND_CLASSES)}

BACKGROUND_CLASSES: Tuple[str, ...] = (
    "highway",
    "parking_lot",
    "downtown",
    "bridge",
    "construction_site",
    "desert_road",
    "park",
    "forest_path",
)
BACKGROUND_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(BACKGROUND_CLASSES)}
ID_TO_BACKGROUND: Dict[int, str] = {idx: name for idx, name in enumerate(BACKGROUND_CLASSES)}

NUM_FOREGROUND_CLASSES = 4
NUM_BACKGROUND_CLASSES = 8
NUM_GROUPS = 32

SPLIT_NAME_TO_ID: Dict[str, int] = {"train": 0, "val": 1, "test": 2}
SPLIT_ID_TO_NAME: Dict[int, str] = {0: "train", 1: "val", 2: "test"}

ALLOWED_GROUP_ROLES: Tuple[str, ...] = ("bias_aligned", "bias_conflicting", "neutral")

METADATA_COLUMNS: Tuple[str, ...] = (
    "img_id",
    "img_filename",
    "y",
    "split",
    "place",
    "place_filename",
)

EXPECTED_TOTAL_ACCEPTED = 12000
EXPECTED_SPLIT_TOTALS: Dict[str, int] = {"train": 7200, "val": 1920, "test": 2880}
EXPECTED_TRAIN_PER_CLASS = 1800
EXPECTED_TRAIN_MIN_PER_GROUP = 60
EXPECTED_VAL_PER_GROUP = 60
EXPECTED_TEST_PER_GROUP = 90

EXPECTED_OUTPUT_WIDTH = 256
EXPECTED_OUTPUT_HEIGHT = 256
EXPECTED_OUTPUT_QUALITY = 90
EXPECTED_JPEG_SUBSAMPLING = 2  # 4:2:0 fixed across all images


def group_id_from_yp(y: int, place: int) -> int:
    """Compute canonical group_id = y * 8 + place."""
    if not (0 <= int(y) < NUM_FOREGROUND_CLASSES):
        raise ValueError(f"Foreground y out of range [0, 3]: {y}")
    if not (0 <= int(place) < NUM_BACKGROUND_CLASSES):
        raise ValueError(f"Background place out of range [0, 7]: {place}")
    return int(y) * NUM_BACKGROUND_CLASSES + int(place)


def yp_from_group_id(group_id: int) -> Tuple[int, int]:
    """Invert group_id = y * 8 + place into (y, place)."""
    if not (0 <= int(group_id) < NUM_GROUPS):
        raise ValueError(f"group_id out of range [0, 31]: {group_id}")
    g = int(group_id)
    return g // NUM_BACKGROUND_CLASSES, g % NUM_BACKGROUND_CLASSES


def group_name(group_id: int) -> str:
    y, place = yp_from_group_id(group_id)
    return f"{ID_TO_FOREGROUND[y]}__on__{ID_TO_BACKGROUND[place]}"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def load_yaml(path: Path | str) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"YAML file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(data).__name__}")
    return data


def resolve_project_root(config_path: Path | str) -> Path:
    """Resolve the project root directory from configs/pipeline.yaml."""
    p = Path(config_path).resolve()
    if p.parent.name == "configs":
        return p.parent.parent
    return p.parent


def resolve_path(project_root: Path, rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (project_root / p).resolve()


def validate_pipeline_config(cfg: Mapping[str, Any]) -> None:
    """Enforce non-negotiable specification invariants on pipeline.yaml."""
    ds = cfg.get("dataset", {})
    if int(ds.get("total_final_accepted", -1)) != EXPECTED_TOTAL_ACCEPTED:
        raise ValueError(
            f"dataset.total_final_accepted must be {EXPECTED_TOTAL_ACCEPTED}, "
            f"got {ds.get('total_final_accepted')}"
        )
    out = ds.get("output", {})
    if (
        int(out.get("width", -1)) != EXPECTED_OUTPUT_WIDTH
        or int(out.get("height", -1)) != EXPECTED_OUTPUT_HEIGHT
        or str(out.get("color_mode", "")).upper() != "RGB"
        or str(out.get("format", "")).upper() != "JPEG"
        or int(out.get("quality", -1)) != EXPECTED_OUTPUT_QUALITY
    ):
        raise ValueError(f"Output format violates frozen 256x256 RGB JPEG q90 spec: {out}")

    fg_cfg = cfg.get("classes", {}).get("foreground", {})
    if {k: int(v) for k, v in fg_cfg.items()} != FOREGROUND_TO_ID:
        raise ValueError(f"Foreground class mapping mismatch: {fg_cfg} != {FOREGROUND_TO_ID}")

    bg_cfg = cfg.get("classes", {}).get("background", {})
    if {k: int(v) for k, v in bg_cfg.items()} != BACKGROUND_TO_ID:
        raise ValueError(f"Background class mapping mismatch: {bg_cfg} != {BACKGROUND_TO_ID}")

    if cfg.get("sources", {}).get("foreground", {}).get("use_coco_polygon_masks", False):
        raise ValueError(
            "use_coco_polygon_masks MUST be false; BiRefNet soft alpha is non-negotiable."
        )

    split_ids = cfg.get("splits", {}).get("ids", {})
    if {k: int(v) for k, v in split_ids.items()} != SPLIT_NAME_TO_ID:
        raise ValueError(f"Split IDs must be {{train: 0, val: 1, test: 2}}, got {split_ids}")

    meta_cols = tuple(cfg.get("export", {}).get("metadata_columns", ()))
    if meta_cols != METADATA_COLUMNS:
        raise ValueError(f"metadata_columns must be {METADATA_COLUMNS}, got {meta_cols}")


def load_pipeline_config(config_path: Path | str) -> Tuple[Dict[str, Any], Path]:
    cfg_path = Path(config_path).resolve()
    cfg = load_yaml(cfg_path)
    validate_pipeline_config(cfg)
    root = resolve_project_root(cfg_path)
    return cfg, root


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"Cannot infer fieldnames for empty CSV: {path}")
        fieldnames = list(rows[0].keys())
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(fieldnames))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write(line)
        f.flush()


def hardware_summary() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpu_name": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


class CheckpointManager:
    """Resumable stage checkpoint store under data/work/checkpoints/."""

    def __init__(self, project_root: Path):
        self.dir = project_root / "data" / "work" / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, stage_name: str) -> Path:
        return self.dir / f"{stage_name}.json"

    def load(self, stage_name: str) -> Optional[Dict[str, Any]]:
        p = self.path_for(stage_name)
        if not p.is_file():
            return None
        return read_json(p)

    def save(self, stage_name: str, payload: Mapping[str, Any]) -> Path:
        p = self.path_for(stage_name)
        enriched = {
            "stage": stage_name,
            "updated_at_utc": utc_now_iso(),
            **dict(payload),
        }
        write_json(p, enriched)
        return p

    def is_done(self, stage_name: str, fingerprint: Optional[str] = None) -> bool:
        ckpt = self.load(stage_name)
        if not ckpt or ckpt.get("status") != "completed":
            return False
        if fingerprint is not None and ckpt.get("fingerprint") != fingerprint:
            return False
        return True


def record_run_event(
    project_root: Path,
    stage: str,
    status: str,
    seed: int,
    params: Optional[Mapping[str, Any]] = None,
    runtime_sec: Optional[float] = None,
    model_versions: Optional[Mapping[str, Any]] = None,
    details: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Append an auditable run-log entry to reports/run_log.jsonl."""
    log_path = project_root / "reports" / "run_log.jsonl"
    append_jsonl(
        log_path,
        {
            "timestamp_utc": utc_now_iso(),
            "stage": stage,
            "status": status,
            "seed": seed,
            "runtime_sec": None if runtime_sec is None else round(float(runtime_sec), 3),
            "model_versions": dict(model_versions or {}),
            "params": dict(params or {}),
            "hardware": hardware_summary(),
            "details": dict(details or {}),
        },
    )
    return log_path
