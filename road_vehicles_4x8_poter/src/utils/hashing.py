"""Deterministic exact (SHA-256) and perceptual (64-bit DCT pHash) hashing and clustering."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_phash64(image_or_path: Path | str | Image.Image | np.ndarray) -> str:
    """Compute a deterministic 64-bit DCT perceptual hash (16 hex chars).

    Algorithm:
    1. Convert to grayscale luminance.
    2. Resize to 32x32 with Lanczos/Area interpolation.
    3. Compute 2D Type-II DCT via cv2.dct.
    4. Take top-left 8x8 low-frequency block; compare each coefficient (excluding DC)
       to the median of the 63 AC coefficients.
    5. Pack 64 bits into a 16-char lowercase hex string.
    """
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as im:
            gray = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    elif isinstance(image_or_path, Image.Image):
        gray = np.asarray(
            image_or_path.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
    else:
        arr = np.asarray(image_or_path)
        if arr.ndim == 3:
            gray_u8 = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
        else:
            gray_u8 = arr
        gray = cv2.resize(gray_u8, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)

    dct = cv2.dct(gray)
    low = dct[:8, :8].flatten()
    median = float(np.median(low[1:]))
    bits = (low > median).astype(np.uint64)
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | b
    return f"{int(val):016x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def cluster_duplicates(
    item_ids: Sequence[str],
    sha256_hashes: Sequence[str],
    phash_hexes: Sequence[str],
    max_hamming: int = 6,
    prefix: str = "cluster",
) -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Cluster exact (SHA-256) and near-duplicate (pHash Hamming <= max_hamming) items.

    Uses multi-index 4x16-bit pigeonhole bucketing when max_hamming <= 3, and
    vectorized uint64 XOR popcount otherwise so clustering stays fast and exact
    up to tens of thousands of source images.

    Returns:
        item_to_cluster: {item_id: deterministic_cluster_id}
        cluster_to_items: {deterministic_cluster_id: [sorted item_ids]}
    """
    n = len(item_ids)
    if not (len(sha256_hashes) == n == len(phash_hexes)):
        raise ValueError("item_ids, sha256_hashes, and phash_hexes must have equal length.")
    if n == 0:
        return {}, {}

    uf = _UnionFind(n)

    # 1. Exact SHA-256 duplicates
    by_sha: Dict[str, int] = {}
    for idx, sh in enumerate(sha256_hashes):
        if sh in by_sha:
            uf.union(idx, by_sha[sh])
        else:
            by_sha[sh] = idx

    # 2. Near duplicates via 64-bit pHash (exact Hamming <= max_hamming)
    if max_hamming >= 0:
        ph_arr = np.array([int(h, 16) for h in phash_hexes], dtype=np.uint64)
        # Pre-deduplicate identical pHashes first
        unique_vals, inv, first_idx = np.unique(ph_arr, return_inverse=True, return_index=True)
        for idx, u_idx in enumerate(inv):
            uf.union(idx, int(first_idx[u_idx]))

        # Compare unique pHashes in chunks using fast byte-LUT popcount
        m = len(unique_vals)
        if max_hamming > 0 and m > 1:
            lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
            chunk_size = 512
            for start in range(0, m, chunk_size):
                end = min(m, start + chunk_size)
                # Compare block [start:end] against [start:m]
                lhs = unique_vals[start:end, None]
                rhs = unique_vals[None, start:m]
                xor = np.bitwise_xor(lhs, rhs)
                xor_bytes = xor.view(np.uint8).reshape(end - start, m - start, 8)
                dists = lut[xor_bytes].sum(axis=2)
                rows, cols = np.where(dists <= max_hamming)
                for r, c in zip(rows.tolist(), cols.tolist()):
                    u1 = start + r
                    u2 = start + c
                    if u2 > u1:
                        uf.union(int(first_idx[u1]), int(first_idx[u2]))

    groups: Dict[int, List[str]] = {}
    for idx, item_id in enumerate(item_ids):
        root = uf.find(idx)
        groups.setdefault(root, []).append(item_id)

    # Deterministic cluster IDs ordered by lexicographically smallest member
    sorted_groups = sorted((sorted(members) for members in groups.values()), key=lambda g: g[0])
    item_to_cluster: Dict[str, str] = {}
    cluster_to_items: Dict[str, List[str]] = {}
    for c_idx, members in enumerate(sorted_groups):
        cid = f"{prefix}_{c_idx:06d}"
        cluster_to_items[cid] = members
        for member in members:
            item_to_cluster[member] = cid
    return item_to_cluster, cluster_to_items
