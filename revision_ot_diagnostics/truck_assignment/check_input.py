"""Recover the frozen worker layout when an attached dataset organizes JPEGs differently."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def match_loose_images(inputs, cache, manifest, digest):
    by_hash = {}
    for row in manifest.itertuples():
        by_hash.setdefault(row.output_sha256, []).append(row.img_filename)
    seen = set()
    found = {}
    examples = []
    scanned = 0
    print(f"Checking attached JPEGs under {inputs} against {len(manifest)} frozen images.", flush=True)
    for parent, subdirs, files in os.walk(inputs, followlinks=True):
        folder = Path(parent)
        resolved = folder.resolve()
        if resolved in seen:
            subdirs.clear()
            continue
        seen.add(resolved)
        for filename in files:
            path = folder / filename
            if len(examples) < 8:
                examples.append(str(path.relative_to(inputs)))
            if path.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            scanned += 1
            for name in by_hash.get(digest(path), ()):
                found[name] = path
        if len(found) == len(manifest):
            break
    if len(found) != len(manifest):
        missing = next(name for name in manifest.img_filename if name not in found)
        raise FileNotFoundError(
            f"RoadVehicles: matched {len(found)}/{len(manifest)} frozen images in {scanned} JPEGs. "
            f"Example missing: {missing}. Visible files: {examples}. "
            "Attach TruckRare_5840_images.zip or the original Block C image dataset.")
    cache.mkdir(parents=True, exist_ok=True)
    # Publish each verified image link atomically, so an interrupted check can be retried.
    with TemporaryDirectory(dir=cache.parent) as tmp:
        pending = Path(tmp) / "image"
        for name, src_path in found.items():
            dest = cache / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            pending.symlink_to(src_path.resolve())
            pending.replace(dest)
    print(f"Matched {len(found)} frozen JPEGs by content.", flush=True)
