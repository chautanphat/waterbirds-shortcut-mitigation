"""Walk attached Kaggle datasets, including directory links and nested mounts."""
import os
from pathlib import Path


def input_files(root, probe_name, dataset_names):
    visited = set()
    for dirname, subdirs, files in os.walk(root, followlinks=True):
        folder = Path(dirname)
        resolved = folder.resolve()
        if resolved in visited:
            subdirs.clear()
            continue
        visited.add(resolved)
        for name in files:
            path = folder / name
            if name == probe_name:
                yield "probe", path
            elif path.suffix.lower() == ".zip" or name.lower() in dataset_names:
                yield "archive", path
