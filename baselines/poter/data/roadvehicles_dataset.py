import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from models import model_attributes
from data.confounder_dataset import ConfounderDataset
from data.cub_dataset import get_transform_cub


FOREGROUND_CLASSES = ("car", "motorcycle", "truck", "bicycle")
BACKGROUND_CLASSES = (
    "highway",
    "parking_lot",
    "downtown",
    "bridge",
    "construction_site",
    "desert_road",
    "park",
    "forest_path",
)


def resolve_roadvehicles_dir(root_dir):
    """Locate the directory containing RoadVehicles metadata.csv."""
    root = Path(root_dir)
    candidates = [
        root,
        root / "data" / "final_dataset",
        root / "final_dataset",
        root / "data",
    ]
    for candidate in candidates:
        if (candidate / "metadata.csv").is_file():
            return str(candidate)
    raise ValueError(
        f"RoadVehicles metadata.csv not found under {root}. "
        f"Checked: {[str(c) for c in candidates]}"
    )


class RoadVehiclesDataset(ConfounderDataset):
    """Road-Vehicles 4x8 dataset (4 vehicle classes x 8 backgrounds = 32 groups)."""

    _fast_metadata_arrays = True

    def __init__(
        self,
        root_dir,
        target_name="vehicle",
        confounder_names=("place",),
        augment_data=False,
        augment_photometric=False,
        augment_rotate=False,
        model_type="resnet50",
    ):
        self.root_dir = root_dir
        self.target_name = target_name
        self.confounder_names = list(confounder_names)
        self.model_type = model_type
        self.augment_data = augment_data
        self.augment_photometric = augment_photometric
        self.augment_rotate = augment_rotate

        self.data_dir = resolve_roadvehicles_dir(self.root_dir)
        self.metadata_df = pd.read_csv(os.path.join(self.data_dir, "metadata.csv"))

        self.y_array = self.metadata_df["y"].to_numpy(dtype=np.int64)
        self.confounder_array = self.metadata_df["place"].to_numpy(dtype=np.int64)

        self.n_classes = len(FOREGROUND_CLASSES)
        self.n_backgrounds = len(BACKGROUND_CLASSES)
        self.n_confounders = 1
        self.n_groups = self.n_classes * self.n_backgrounds

        if not np.isin(self.y_array, np.arange(self.n_classes)).all():
            raise ValueError("RoadVehicles metadata.csv has y values outside 0..3.")
        if not np.isin(self.confounder_array, np.arange(self.n_backgrounds)).all():
            raise ValueError("RoadVehicles metadata.csv has place values outside 0..7.")

        self.group_array = (
            self.y_array * self.n_backgrounds + self.confounder_array
        ).astype(np.int64)

        self.filename_array = self.metadata_df["img_filename"].astype(str).to_numpy()
        self.split_array = self.metadata_df["split"].to_numpy(dtype=np.int64)
        self.split_dict = {
            "train": 0,
            "val": 1,
            "test": 2,
        }

        if model_attributes[self.model_type]["feature_type"] == "precomputed":
            self.features_mat = torch.from_numpy(
                np.load(
                    os.path.join(
                        root_dir,
                        "features",
                        model_attributes[self.model_type]["feature_filename"],
                    )
                )
            ).float()
            self.train_transform = None
            self.eval_transform = None
        else:
            self.features_mat = None
            self.train_transform = get_transform_cub(
                self.model_type,
                train=True,
                augment_data=augment_data,
                augment_photometric=augment_photometric,
                augment_rotate=augment_rotate,
            )
            self.eval_transform = get_transform_cub(
                self.model_type,
                train=False,
                augment_data=augment_data,
                augment_photometric=augment_photometric,
                augment_rotate=augment_rotate,
            )

    def group_str(self, group_idx):
        gid = int(group_idx)
        y = gid // self.n_backgrounds
        place = gid % self.n_backgrounds
        return (
            f"y = {y} ({FOREGROUND_CLASSES[y]}), "
            f"place = {place} ({BACKGROUND_CLASSES[place]})"
        )
