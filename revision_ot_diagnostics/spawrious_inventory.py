"""Build the fixed CPU screening allocation from the official M2M archive."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import heapq
import io
import json
from pathlib import Path, PurePosixPath
import tarfile
import urllib.request

from PIL import Image

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence" / "spawrious_cpu"
IMAGES = HERE.parent / "tmp" / "spawrious_cpu_images"
URL = "https://www.dropbox.com/s/5usem63nfub266y/spawrious__m2m.tar.gz?dl=1"
CLASSES = {"bulldog": 125, "dachshund": 375, "labrador": 500, "corgi": 1000}
SCENES = ("dirt", "jungle", "snow", "beach")
SPLIT_ORDER = ("test", "validation_audit", "checkpoint", "ot_reference", "train")


def is_conflict(breed, scene):
    return (scene in SCENES[2:]) == (breed in ("bulldog", "dachshund"))


def demand(breed, scene):
    conflicts = CLASSES[breed] * 12 // 100
    conflict = is_conflict(breed, scene)
    scenes = [s for s in SCENES if is_conflict(breed, s) == conflict]
    base, remainder = divmod(conflicts if conflict else CLASSES[breed] - conflicts, 2)
    return dict(test=100, validation_audit=50, checkpoint=10,
                ot_reference=30 if conflict else 0,
                train=base + (scenes.index(scene) < remainder))


def rank(name):
    return int.from_bytes(sha256(("spawrious-m2m-hard-8x-v1|" + name).encode()).digest(), "big")


def scan():
    inventory = Counter()
    selected = defaultdict(list)
    request = urllib.request.Request(URL, headers={"User-Agent": "SpawriousResearchInventory/1.0"})
    with urllib.request.urlopen(request, timeout=40) as response:
        upstream = {"url": URL, "content_length": response.headers.get("Content-Length"),
                    "etag": response.headers.get("ETag")}
        print("Reading archive", upstream, flush=True)
        with tarfile.open(fileobj=response, mode="r|gz", bufsize=512 * 1024) as archive:
            for index, member in enumerate(archive):
                if index % 10000 == 0:
                    print(f"{index:,} entries scanned, {sum(inventory.values()):,} relevant images", flush=True)
                if not member.isfile():
                    continue
                path = PurePosixPath(member.name)
                if len(path.parts) != 5 or path.parts[:2] != ("spawrious224", "0"):
                    continue
                _, _, scene, breed, name = path.parts
                if scene not in SCENES or breed not in CLASSES or path.suffix.lower() != ".png":
                    continue
                if not name.startswith(f"{scene}_{breed}_") or not path.stem.rsplit("_", 1)[-1].isdigit():
                    raise ValueError(f"Unexpected upstream image name: {path}")
                key = breed, scene
                inventory[key] += 1
                heap = selected[key]
                limit = sum(demand(*key).values())
                priority = -rank(str(path))
                if len(heap) == limit and priority <= heap[0][0]:
                    continue
                candidate = (priority, str(path), archive.extractfile(member).read())
                if len(heap) < limit:
                    heapq.heappush(heap, candidate)
                else:
                    heapq.heapreplace(heap, candidate)
    return upstream, inventory, selected


def main():
    upstream, inventory, selected = scan()
    manifest = []
    groups = []
    file_hashes = set()
    pixel_hashes = set()
    for class_id, breed in enumerate(CLASSES):
        for scene_id, scene in enumerate(SCENES):
            group = class_id * len(SCENES) + scene_id
            key = breed, scene
            allocation = demand(*key)
            ordered = sorted(selected[key], reverse=True)
            if len(ordered) != sum(allocation.values()):
                raise ValueError(f"Insufficient inventory for {key}: {inventory[key]} images")
            groups.append(dict(group=group, breed=breed, scene=scene, conflict=is_conflict(*key),
                               available=inventory[key], **allocation))
            offset = 0
            for split in SPLIT_ORDER:
                for _, name, raw in ordered[offset:offset + allocation[split]]:
                    file_hash = sha256(raw).hexdigest()
                    with Image.open(io.BytesIO(raw)) as image:
                        rgb = image.convert("RGB")
                        if rgb.size != (224, 224):
                            raise ValueError(f"Unexpected image size for {name}: {rgb.size}")
                        pixel_hash = sha256(rgb.tobytes()).hexdigest()
                    if file_hash in file_hashes or pixel_hash in pixel_hashes:
                        raise ValueError(f"Duplicate content in selected subset: {name}")
                    file_hashes.add(file_hash)
                    pixel_hashes.add(pixel_hash)
                    relative = PurePosixPath(breed, scene, PurePosixPath(name).name)
                    destination = IMAGES.joinpath(*relative.parts)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(raw)
                    manifest.append(dict(split=split, group=group, y=class_id, breed=breed, scene=scene,
                                         conflict=is_conflict(*key), archive_member=name, image_path=str(relative),
                                         sha256=file_hash, rgb_sha256=pixel_hash))
                offset += allocation[split]
    assert len(manifest) == 4800 and len(file_hashes) == len(pixel_hashes) == 4800
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("manifest.csv", manifest), ("inventory.csv", groups)):
        with (EVIDENCE / filename).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    receipt = {
        "upstream": upstream, "manifest_sha256": sha256((EVIDENCE / "manifest.csv").read_bytes()).hexdigest(),
        "split_counts": dict(Counter(row["split"] for row in manifest)),
        "unique_encoded_hashes": len(file_hashes), "unique_decoded_rgb_hashes": len(pixel_hashes),
    }
    (EVIDENCE / "inventory_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
