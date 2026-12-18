"""Locate the locked B2 JPEG paths in an attached dataset before starting GPU work."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile
from kaggle_inputs import input_files


def prepare_input(inputs, cache, filenames):
    required = set(filenames)
    probe = min(required)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "train"

    def complete(root):
        return all((root / name).is_file() for name in required)

    if complete(target):
        return target
    seen = []
    if inputs.is_dir():
        archives = []
        for kind, match in input_files(inputs, Path(probe).name, {"track1", "track_1", "track-1"}):
            if kind == "archive":
                archives.append(match)
                continue
            root = match.parents[2]
            if root / probe == match and complete(root):
                if target.is_symlink():
                    target.unlink()
                if target.exists():
                    raise RuntimeError(f"Incomplete previous image folder at {target}. Restart the Kaggle session.")
                target.symlink_to(root.resolve(), target_is_directory=True)
                return target
        for path in archives:
            try:
                with ZipFile(path) as z:
                    names = set(z.namelist())
                    seen.append(str(path))
                    for member in sorted(names):
                        if member != probe and not member.endswith("/" + probe):
                            continue
                        prefix = member[:-len(probe)]
                        if not all(prefix + name in names for name in required):
                            continue
                        with TemporaryDirectory(dir=cache) as tmp:
                            stage = Path(tmp) / "images"
                            for name in required:
                                dest = stage / name
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                with z.open(prefix + name) as src, dest.open("wb") as out:
                                    shutil.copyfileobj(src, out)
                            if target.is_symlink():
                                target.unlink()
                            if target.exists():
                                raise RuntimeError(f"Incomplete previous image folder at {target}. Restart the Kaggle session.")
                            stage.rename(target)
                        print(f"B2 image archive: {path}", flush=True)
                        return target
            except BadZipFile:
                seen.append(f"{path} (invalid ZIP)")
    attached = sorted(p.name for p in inputs.iterdir()) if inputs.is_dir() else []
    raise FileNotFoundError(
        f"Missing complete NICO++ Track-1 image input ({len(required)} locked paths). "
        f"Mounted entries: {attached}. ZIPs inspected: {seen[:12]}. "
        f"Add the original B2 image dataset or Track-1 ZIP via Add Input. Example required path: {probe}. "
        "E1/E2 result ZIPs contain predictions, not the training images.")
