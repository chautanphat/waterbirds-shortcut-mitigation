"""Use the canonical JPEG tree, a mounted Stanford archive, or a verified download."""
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from historical import sha256_file

DATASET = "waterbird_complete95_forest2water2"


def prepare_input(inputs, cache, filenames):
    required = set(filenames)
    probe = min(required)
    target = cache / "train"
    cache.mkdir(parents=True, exist_ok=True)
    if target.is_dir():
        return target
    from kaggle_inputs import input_files
    for kind,match in input_files(inputs,Path(probe).name,set()):
        if kind!="probe":continue
        root = match.parents[1]
        if root / probe == match and all((root / name).is_file() for name in required):
            target.symlink_to(root.resolve(), target_is_directory=True)
            return target

    cfg = json.loads(Path(__file__).with_name("wb.json").read_bytes())
    archives = list(inputs.rglob(DATASET + ".tar.gz"))
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        if archives:
            path = archives[0]
        else:
            path = Path(tmp) / (DATASET + ".tar.gz")
            print("Downloading the original Waterbirds archive", flush=True)
            with urllib.request.urlopen(cfg["url"], timeout=120) as response, path.open("wb") as out:
                shutil.copyfileobj(response, out)
        if sha256_file(path) != cfg["archive_sha256"]:
            raise ValueError("Waterbirds archive hash mismatch. Attach the original Stanford archive.")
        stage = Path(tmp) / "images"
        with tarfile.open(path, "r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = "/".join(member.name.split("/")[-2:])
                if name not in required:
                    continue
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
                required.remove(name)
        if required:
            raise ValueError(f"Missing {len(required)} canonical Waterbirds images")
        stage.rename(target)
    return target
