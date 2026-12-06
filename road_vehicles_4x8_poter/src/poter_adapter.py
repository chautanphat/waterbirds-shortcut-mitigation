"""Real POTER Integration Adapter for Road-Vehicles 4x8 (Sections 2.6, 13, 14 — Gate 7).

Directly integrates with the repository's actual POTER implementation in `baselines/poter/`:
- `baselines/poter/extract_features.py`: `_parse_ref_per_group`, `make_reference_subset`,
  `_ResNet50FeatureExtractor`
- `baselines/poter/ot_reweight.py`: `compute_ot_potentials`, `compute_sample_weights`
- `baselines/poter/data/confounder_dataset.py`: `ConfounderDataset`
- `baselines/poter/data/dro_dataset.py`: `DRODataset` (and its `WeightedRandomSampler`)

Fixes discovered during real POTER codebase inspection:
1. `CUBDataset` hardcoded `n_classes = 2`, `n_groups = 4`, and binary `group_array = 2*y + place`.
   `RoadVehiclesConfounderDataset` sets `n_classes = 4`, `n_groups = 32`, `group_array = y * 8 + place`.
2. `ConfounderDataset.group_str()` used binary bit formatting (`01b`), which breaks for 8 backgrounds.
   Overridden here to format `y = {y} ({fg}), place = {place} ({bg})`.
3. `DRODataset.__init__` iterates every image on disk just to build `_group_array` and `_y_array`.
   `RoadVehiclesDRODataset` subclasses `DRODataset` to populate `_group_array`, `_y_array`,
   `_group_counts`, `_y_counts` directly from metadata arrays while keeping `DRODataset.__getitem__`
   and `DRODataset.get_loader` (including `WeightedRandomSampler`) 100% intact.
4. `LossComputer.avg_group_acc` silently sets empty groups to 0.0.
   `evaluate_32_groups()` explicitly tracks per-group counts, lists any `empty_groups`, and computes
   `worst_group_accuracy = min(acc_g for g in 0..31)` ONLY when all 32 groups are non-empty
   (explicitly returning `None` if any group is empty).
5. Training strictly does NOT pass `place`/group labels into the training loss or sampler:
   OT weights are computed purely from `(X_train, y_train)` vs `(X_ref, y_ref)` and fed into
   `WeightedRandomSampler` via `train_data.get_loader(train=True, reweight_groups=False, sample_weights=...)`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

from .utils.config import (
    BACKGROUND_CLASSES,
    FOREGROUND_CLASSES,
    METADATA_COLUMNS,
    NUM_BACKGROUND_CLASSES,
    NUM_FOREGROUND_CLASSES,
    NUM_GROUPS,
    SPLIT_NAME_TO_ID,
    group_id_from_yp,
    record_run_event,
    resolve_path,
    utc_now_iso,
    write_json,
    yp_from_group_id,
)


def _locate_poter_baseline_dir(project_root: Path) -> Path:
    candidates = [
        project_root / "baselines" / "poter",
        project_root.parent / "baselines" / "poter",
        Path(__file__).resolve().parents[1] / "baselines" / "poter",
        Path(__file__).resolve().parents[2] / "baselines" / "poter",
    ]
    for c in candidates:
        if (c / "ot_reweight.py").is_file() and (c / "extract_features.py").is_file():
            return c.resolve()
    raise FileNotFoundError(
        f"Could not locate repository baselines/poter directory. Checked: {[str(c) for c in candidates]}"
    )


def _import_poter_modules(project_root: Path) -> Dict[str, Any]:
    poter_dir = _locate_poter_baseline_dir(project_root)
    poter_str = str(poter_dir)
    if poter_str not in sys.path:
        sys.path.insert(0, poter_str)

    import extract_features as poter_extract
    import ot_reweight as poter_ot
    from data.confounder_dataset import ConfounderDataset
    from data.dro_dataset import DRODataset

    return {
        "poter_dir": poter_dir,
        "extract_features": poter_extract,
        "ot_reweight": poter_ot,
        "ConfounderDataset": ConfounderDataset,
        "DRODataset": DRODataset,
    }


def get_roadvehicles_transform(train: bool = False, augment_data: bool = False):
    """Match baselines/poter/data/cub_dataset.py ResNet50 transform on 256x256 inputs."""
    target_resolution = (224, 224)
    if (not train) or (not augment_data):
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.CenterCrop(target_resolution),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                target_resolution,
                scale=(0.7, 1.0),
                ratio=(1.0, 4.0 / 3.0),
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


class RoadVehiclesConfounderDataset(Dataset):
    """POTER-compatible 4-class x 8-background (32-group) dataset reading 6-column metadata.csv."""

    def __init__(
        self,
        dataset_root: Path | str,
        augment_data: bool = False,
        train_transform=None,
        eval_transform=None,
    ):
        self.data_dir = Path(dataset_root).resolve()
        self.metadata_path = self.data_dir / "metadata.csv"
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"metadata.csv not found at {self.metadata_path}")

        self.metadata_df = pd.read_csv(self.metadata_path)
        if tuple(self.metadata_df.columns) != METADATA_COLUMNS:
            raise ValueError(
                f"metadata.csv schema mismatch: expected {METADATA_COLUMNS}, "
                f"got {tuple(self.metadata_df.columns)}"
            )

        self.y_array = self.metadata_df["y"].to_numpy(dtype=np.int64)
        self.confounder_array = self.metadata_df["place"].to_numpy(dtype=np.int64)
        self.split_array = self.metadata_df["split"].to_numpy(dtype=np.int64)
        self.filename_array = self.metadata_df["img_filename"].astype(str).to_numpy()
        self.img_id_array = self.metadata_df["img_id"].to_numpy(dtype=np.int64)

        if not np.isin(self.y_array, np.arange(NUM_FOREGROUND_CLASSES)).all():
            raise ValueError("metadata.csv contains invalid foreground y outside 0..3.")
        if not np.isin(self.confounder_array, np.arange(NUM_BACKGROUND_CLASSES)).all():
            raise ValueError("metadata.csv contains invalid place outside 0..7.")
        if not np.isin(self.split_array, [0, 1, 2]).all():
            raise ValueError("metadata.csv contains invalid split outside {0, 1, 2}.")

        self.n_classes = NUM_FOREGROUND_CLASSES
        self.n_confounders = 1
        self.n_groups = NUM_GROUPS
        self.group_array = (self.y_array * NUM_BACKGROUND_CLASSES + self.confounder_array).astype(np.int64)
        self.split_dict = dict(SPLIT_NAME_TO_ID)

        self.train_transform = train_transform or get_roadvehicles_transform(train=True, augment_data=augment_data)
        self.eval_transform = eval_transform or get_roadvehicles_transform(train=False, augment_data=False)

    def __len__(self) -> int:
        return len(self.filename_array)

    def __getitem__(self, idx: int):
        y = int(self.y_array[idx])
        g = int(self.group_array[idx])
        img_path = self.data_dir / self.filename_array[idx]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
            if int(self.split_array[idx]) == self.split_dict["train"] and self.train_transform:
                x = self.train_transform(img)
            elif self.eval_transform:
                x = self.eval_transform(img)
            else:
                x = transforms.ToTensor()(img)
        return x, y, g

    def get_splits(self, splits=("train", "val", "test")) -> Dict[str, Subset]:
        subsets: Dict[str, Subset] = {}
        for sp in splits:
            if sp not in self.split_dict:
                raise ValueError(f"Unknown split '{sp}'")
            indices = np.where(self.split_array == self.split_dict[sp])[0]
            subsets[sp] = Subset(self, indices.tolist())
        return subsets

    def group_str(self, group_idx: int) -> str:
        y, place = yp_from_group_id(int(group_idx))
        return f"y={y} ({FOREGROUND_CLASSES[y]}), place={place} ({BACKGROUND_CLASSES[place]})"


def wrap_as_poter_dro_dataset(subset: Subset, base_dataset: RoadVehiclesConfounderDataset, project_root: Path):
    """Wrap a split Subset in the repository's actual `DRODataset` without decoding every JPEG during __init__."""
    mods = _import_poter_modules(project_root)
    DRODataset = mods["DRODataset"]

    class FastRoadVehiclesDRODataset(DRODataset):
        def __init__(self, sub: Subset, base: RoadVehiclesConfounderDataset):
            self.dataset = sub
            self.process_item = None
            self.n_groups = base.n_groups
            self.n_classes = base.n_classes
            self.group_str = base.group_str
            idx_arr = np.asarray(sub.indices, dtype=np.int64)
            self._group_array = torch.from_numpy(base.group_array[idx_arr].copy()).long()
            self._y_array = torch.from_numpy(base.y_array[idx_arr].copy()).long()
            self._img_id_array = base.img_id_array[idx_arr].copy()
            self._group_counts = (torch.arange(self.n_groups).unsqueeze(1) == self._group_array).sum(1).float()
            self._y_counts = (torch.arange(self.n_classes).unsqueeze(1) == self._y_array).sum(1).float()

    return FastRoadVehiclesDRODataset(subset, base_dataset)


def evaluate_32_groups(
    preds: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate overall accuracy, all 32 group accuracies, explicit empty groups, and 32-group WGA."""
    p = np.asarray(preds, dtype=np.int64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    g = np.asarray(groups, dtype=np.int64).reshape(-1)
    if len(y) == 0 or not (p.shape == y.shape == g.shape):
        raise ValueError("Invalid prediction/label/group shapes for 32-group evaluation.")
    if not (np.isin(p, np.arange(NUM_FOREGROUND_CLASSES)).all() and np.isin(y, np.arange(NUM_FOREGROUND_CLASSES)).all()):
        raise ValueError("Predictions or labels outside 0..3.")
    if not np.isin(g, np.arange(NUM_GROUPS)).all():
        raise ValueError("Group IDs outside 0..31.")

    counts = np.bincount(g, minlength=NUM_GROUPS)
    hits = np.bincount(g[p == y], minlength=NUM_GROUPS)
    empty_groups = [int(i) for i in np.flatnonzero(counts == 0).tolist()]

    per_group: Dict[str, Dict[str, Any]] = {}
    for gid in range(NUM_GROUPS):
        yy, place = yp_from_group_id(gid)
        c = int(counts[gid])
        h = int(hits[gid])
        per_group[str(gid)] = {
            "group_id": gid,
            "y": yy,
            "foreground_class": FOREGROUND_CLASSES[yy],
            "place": place,
            "background_class": BACKGROUND_CLASSES[place],
            "count": c,
            "correct": h,
            "accuracy": float(h / c) if c > 0 else None,
        }

    wga = None if empty_groups else float(min(hits[gid] / counts[gid] for gid in range(NUM_GROUPS)))
    return {
        "overall_accuracy": float((p == y).mean()),
        "worst_group_accuracy": wga,
        "wga_valid_all_32_groups": len(empty_groups) == 0,
        "empty_groups": empty_groups,
        "num_groups_evaluated": NUM_GROUPS - len(empty_groups),
        "per_group": per_group,
    }


def _build_offline_safe_resnet50_feature_extractor(
    poter_extract_mod, pretrained: bool = True
) -> Tuple[nn.Module, str]:
    """Use POTER's `_ResNet50FeatureExtractor` (ImageNet weights when available/requested)."""
    if pretrained:
        try:
            ext = poter_extract_mod.build_image_feature_extractor()
            return ext, "resnet50_IMAGENET1K_V1"
        except Exception:
            pass
    base = torchvision.models.resnet50(weights=None)
    backbone = nn.Sequential(*list(base.children())[:-1])

    class _LocalResNet50Extractor(nn.Module):
        def __init__(self, bb):
            super().__init__()
            self.bb = bb

        def forward(self, x):
            return self.bb(x).flatten(1)

    return _LocalResNet50Extractor(backbone), "resnet50_uninitialized_offline_fallback"


def run_poter_smoke_test(
    cfg: Mapping[str, Any],
    project_root: Path,
    dataset_root: Optional[Path] = None,
    ref_config_path: Optional[Path] = None,
    pretrained_backbone: bool = True,
    batch_size: int = 32,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    f_power: float = 0.5,
    clip_cap: float = 10.0,
    reg_scale: float = 0.03,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute ALL 10 POTER integration tests from Section 14 (Gate 7).

    Tests:
    1. metadata parser test (strict 6-column schema)
    2. DataLoader smoke test (train/val/test)
    3. forward/loss test with 4 outputs
    4. Ref selection test with all 32 group counts via POTER's `make_reference_subset`
    5. POTER reference & train feature extraction
    6. class-conditioned OT (`compute_ot_potentials`) and sample-weight generation (`compute_sample_weights`)
    7. weighted sampler test (`DRODataset.get_loader(..., sample_weights=...)` using `WeightedRandomSampler`)
    8. one short training epoch (strictly NO training group labels passed to loss or sampler)
    9. Validation accuracy per group across all 32 groups
    10. Test accuracy per group and 32-group WGA
    """
    t0 = time.perf_counter()
    seed = int(cfg["dataset"]["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    mods = _import_poter_modules(project_root)
    poter_extract = mods["extract_features"]
    poter_ot = mods["ot_reweight"]

    export_root = Path(dataset_root) if dataset_root else resolve_path(project_root, cfg["export"]["root"])
    ref_cfg_p = Path(ref_config_path) if ref_config_path else (export_root / "reference_config.json")
    if not ref_cfg_p.is_file():
        raise FileNotFoundError(
            f"reference_config.json not found at {ref_cfg_p}. Run `python run_pipeline.py build-reference` first."
        )
    ref_cfg = json.loads(ref_cfg_p.read_text(encoding="utf-8"))
    ref_cli_arg = ref_cfg["poter_ref_per_group_cli_arg"]

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    # 1. Metadata parser test
    base_ds = RoadVehiclesConfounderDataset(export_root, augment_data=False)
    splits = base_ds.get_splits(("train", "val", "test"))
    train_data = wrap_as_poter_dro_dataset(splits["train"], base_ds, project_root)
    val_data = wrap_as_poter_dro_dataset(splits["val"], base_ds, project_root)
    test_data = wrap_as_poter_dro_dataset(splits["test"], base_ds, project_root)
    assert train_data.n_classes == 4 and train_data.n_groups == 32
    test1_metadata = {
        "passed": True,
        "train_n": len(train_data),
        "val_n": len(val_data),
        "test_n": len(test_data),
        "n_classes": train_data.n_classes,
        "n_groups": train_data.n_groups,
    }

    # 2. DataLoader smoke test
    loader_kw = {"batch_size": batch_size, "num_workers": 0, "pin_memory": (device.type == "cuda")}
    plain_train_loader = train_data.get_loader(train=False, reweight_groups=None, **loader_kw)
    val_loader = val_data.get_loader(train=False, reweight_groups=None, **loader_kw)
    test_loader = test_data.get_loader(train=False, reweight_groups=None, **loader_kw)
    bx, by, bg, bidx = next(iter(plain_train_loader))
    assert bx.ndim == 4 and bx.shape[1] == 3 and bx.shape[-2:] == (224, 224)
    test2_dataloader = {"passed": True, "sample_batch_shape": list(bx.shape)}

    # 3. Forward/loss test with 4 outputs
    if pretrained_backbone:
        try:
            weights_enum = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
            clf = torchvision.models.resnet50(weights=weights_enum)
            clf_init = "resnet50_IMAGENET1K_V1"
        except Exception:
            clf = torchvision.models.resnet50(weights=None)
            clf_init = "resnet50_random_offline"
    else:
        clf = torchvision.models.resnet50(weights=None)
        clf_init = "resnet50_random"
    clf.fc = nn.Linear(clf.fc.in_features, NUM_FOREGROUND_CLASSES)
    clf = clf.to(device)
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        sample_logits = clf(bx.to(device))
        sample_loss = float(criterion(sample_logits, by.long().to(device)).item())
    assert sample_logits.shape == (bx.shape[0], 4)
    test3_forward = {
        "passed": True,
        "classifier_init": clf_init,
        "logits_shape": list(sample_logits.shape),
        "initial_loss": round(sample_loss, 5),
    }

    # 4. Ref selection test with ALL 32 group counts via real POTER make_reference_subset
    parsed_ref_per_group = poter_extract._parse_ref_per_group(ref_cli_arg)
    assert set(parsed_ref_per_group.keys()) == set(range(NUM_GROUPS))
    ref_subset, ref_group_array = poter_extract.make_reference_subset(
        val_data, parsed_ref_per_group, seed=int(ref_cfg.get("selection_seed", seed))
    )
    assert len(ref_subset) == int(ref_cfg["total_reference_count"])
    test4_ref_selection = {
        "passed": True,
        "ref_per_group_entries": len(parsed_ref_per_group),
        "ref_subset_size": len(ref_subset),
        "ref_unique_groups": sorted(set(int(x) for x in ref_group_array.tolist())),
    }

    # 5. POTER reference & train feature extraction
    feat_extractor, feat_ver = _build_offline_safe_resnet50_feature_extractor(
        poter_extract, pretrained=pretrained_backbone
    )
    feat_extractor = feat_extractor.to(device).eval()

    @torch.no_grad()
    def _extract_xy(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        feats, ys = [], []
        for batch in loader:
            x, y = batch[0].to(device), batch[1]
            feats.append(feat_extractor(x).float().cpu())
            ys.append(y)
        return torch.cat(feats, dim=0).numpy(), torch.cat(ys, dim=0).numpy()

    ref_loader = DataLoader(ref_subset, **loader_kw, shuffle=False)
    X_train, y_train = _extract_xy(plain_train_loader)
    X_ref, y_ref = _extract_xy(ref_loader)
    assert X_train.shape[0] == len(train_data) and X_ref.shape[0] == len(ref_subset)
    assert set(int(v) for v in np.unique(y_ref).tolist()) == {0, 1, 2, 3}
    test5_features = {
        "passed": True,
        "extractor": feat_ver,
        "X_train_shape": list(X_train.shape),
        "X_ref_shape": list(X_ref.shape),
    }

    # 6. Class-conditioned OT and sample-weight generation (NO training group labels passed!)
    f_star = poter_ot.compute_ot_potentials(
        X_train, y_train, X_ref, y_ref, reg_scale=reg_scale, device=str(device)
    )
    w_np = poter_ot.compute_sample_weights(f_star, y_train, f_power=f_power, clip_cap=clip_cap)
    sample_weights = torch.from_numpy(w_np).float()
    assert len(sample_weights) == len(train_data)
    assert bool(torch.isfinite(sample_weights).all()) and float(sample_weights.min()) >= 0.0
    test6_ot = {
        "passed": True,
        "f_star_min": round(float(f_star.min()), 5),
        "f_star_max": round(float(f_star.max()), 5),
        "weight_mean": round(float(sample_weights.mean().item()), 5),
        "weight_min": round(float(sample_weights.min().item()), 5),
        "weight_max": round(float(sample_weights.max().item()), 5),
        "uses_train_group_labels": False,
    }

    # 7. Weighted sampler test (real DRODataset.get_loader -> WeightedRandomSampler)
    weighted_train_loader = train_data.get_loader(
        train=True, reweight_groups=False, sample_weights=sample_weights, **loader_kw
    )
    assert isinstance(weighted_train_loader.sampler, torch.utils.data.WeightedRandomSampler)
    test7_sampler = {
        "passed": True,
        "sampler_type": type(weighted_train_loader.sampler).__name__,
        "num_samples": int(weighted_train_loader.sampler.num_samples),
        "replacement": bool(weighted_train_loader.sampler.replacement),
    }

    # 8. One short training epoch (pure ERM loss on OT-weighted sampler — no training group labels!)
    optimizer = torch.optim.SGD(clf.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    clf.train()
    epoch_losses: List[float] = []
    for batch in weighted_train_loader:
        x = batch[0].to(device)
        y = batch[1].long().to(device)
        # Note: batch[2] (train group) is intentionally NOT passed to loss or optimizer!
        optimizer.zero_grad()
        logits = clf(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        epoch_losses.append(float(loss.item()))
    test8_epoch = {
        "passed": True,
        "batches": len(epoch_losses),
        "mean_train_loss": round(float(np.mean(epoch_losses)), 5),
        "train_group_labels_used_in_loss": False,
    }

    # 9 & 10. Evaluate Validation and Test across ALL 32 groups + WGA
    @torch.no_grad()
    def _eval_split(loader: DataLoader) -> Dict[str, Any]:
        clf.eval()
        all_p, all_y, all_g = [], [], []
        for batch in loader:
            x = batch[0].to(device)
            logits = clf(x)
            all_p.append(logits.argmax(dim=1).cpu().numpy())
            all_y.append(batch[1].numpy())
            all_g.append(batch[2].numpy())
        return evaluate_32_groups(np.concatenate(all_p), np.concatenate(all_y), np.concatenate(all_g))

    val_metrics = _eval_split(val_loader)
    test_metrics = _eval_split(test_loader)

    gate7_passed = bool(
        test1_metadata["passed"]
        and test2_dataloader["passed"]
        and test3_forward["passed"]
        and test4_ref_selection["passed"]
        and test5_features["passed"]
        and test6_ot["passed"]
        and test7_sampler["passed"]
        and test8_epoch["passed"]
        and val_metrics["wga_valid_all_32_groups"]
        and test_metrics["wga_valid_all_32_groups"]
    )

    report = {
        "timestamp_utc": utc_now_iso(),
        "poter_baseline_dir": str(mods["poter_dir"]),
        "dataset_root": str(export_root),
        "device": str(device),
        "runtime_sec": round(time.perf_counter() - t0, 3),
        "gate7_passed": gate7_passed,
        "tests": {
            "1_metadata_parser": test1_metadata,
            "2_dataloader_smoke": test2_dataloader,
            "3_four_class_forward_loss": test3_forward,
            "4_ref_selection_32_groups": test4_ref_selection,
            "5_reference_feature_extraction": test5_features,
            "6_class_conditioned_ot_weights": test6_ot,
            "7_weighted_sampler": test7_sampler,
            "8_one_training_epoch": test8_epoch,
            "9_validation_32_group_eval": val_metrics,
            "10_test_32_group_eval_and_wga": test_metrics,
        },
    }
    write_json(project_root / "reports" / "poter_integration_report.json", report)
    record_run_event(
        project_root,
        stage="poter-smoke-test",
        status="completed" if gate7_passed else "failed",
        seed=seed,
        model_versions={"feature_extractor": feat_ver, "classifier": clf_init},
        params={"f_power": f_power, "clip_cap": clip_cap, "reg_scale": reg_scale, "lr": lr},
        runtime_sec=report["runtime_sec"],
        details={
            "gate7_passed": gate7_passed,
            "val_wga": val_metrics["worst_group_accuracy"],
            "test_wga": test_metrics["worst_group_accuracy"],
        },
    )
    if not gate7_passed:
        raise RuntimeError(f"Gate 7 POTER integration check failed: {report}")
    return report
