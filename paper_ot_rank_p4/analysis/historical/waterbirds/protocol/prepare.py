"""Freeze all Waterbirds vectors before training. Use the canonical image tree."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

D = Path(__file__).resolve().parent
if not (D / "historical.py").is_file():
    sys.path.insert(0, str(D.parent / "p1_clean"))
from historical import _decode_rgb_256_path, normalize_u8_batch, sha256_file

cfg = json.loads((D / "P2_protocol.json").read_bytes())


def partition(root):
    assert sha256_file(root / "metadata.csv") == cfg["metadata_sha256"]
    df = pd.read_csv(root / "metadata.csv").sort_values("img_id").reset_index(drop=True)
    df["group_id"] = 2 * df.y + df.place
    df["split_name"] = df.split.map({0: "train", 1: "selection", 2: "test"})
    for group in (1, 2):
        pool = df[(df.split == 1) & (df.group_id == group)]
        order = pool.img_filename.map(lambda s: hashlib.sha256(("P2-WB-v1|" + s).encode()).digest())
        df.loc[order.sort_values().index[:50], "split_name"] = "reference"
    for split in ("train", "selection", "reference", "test"):
        counts = df[df.split_name == split].groupby("group_id").size()
        assert counts.reindex(range(4), fill_value=0).tolist() == cfg["split"][split]
    return df[["img_id", "img_filename", "y", "group_id", "split_name"]]


@torch.inference_mode()
def extract(root, rows):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    weight = Path(torch.hub.get_dir()) / "checkpoints/resnet50-0676ba61.pth"
    assert sha256_file(weight) == cfg["train"]["pretrained_sha256"]
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.to(dev).eval()
    mean = torch.tensor([.485,.456,.406], device=dev).view(1,3,1,1)
    std = torch.tensor([.229,.224,.225], device=dev).view(1,3,1,1)
    features = []
    for start in range(0, len(rows), 32):
        names = rows.img_filename.iloc[start:start+32]
        batch = [_decode_rgb_256_path(root / name)[16:240,16:240] for name in names]
        x = torch.from_numpy(np.stack(batch)).permute(0,3,1,2).contiguous().to(dev)
        features.append(model(normalize_u8_batch(x, mean, std)).cpu().numpy())
        if start % 640 == 0:
            print("Embedding", start, "of", len(rows), flush=True)
    return np.concatenate(features)


def potential(train, ref):
    cost = cdist(train, ref, metric="sqeuclidean")
    eps = .03 * cost.mean()
    kernel = -cost / eps
    n, m = cost.shape
    v = np.zeros(m)
    for step in range(1, 10001):
        u = -np.log(n) - logsumexp(kernel + v, axis=1)
        v = -np.log(m) - logsumexp(kernel + u[:, None], axis=0)
        if step % 10 == 0:
            plan = np.exp(kernel + u[:, None] + v)
            err = max(abs(plan.sum(1)-1/n).sum(), abs(plan.sum(0)-1/m).sum())
            if err < 1e-10:
                centered = eps * (u - np.median(u))
                return centered / np.median(abs(centered)), dict(steps=step, error=err, eps=eps)
    raise RuntimeError("Sinkhorn failed the locked marginal tolerance")


def freeze(rows, x):
    train = rows[rows.split_name == "train"]
    refs = rows[rows.split_name == "reference"]
    classes = train.y.to_numpy()
    g = train.group_id.to_numpy()
    ids = train.img_id.to_numpy()
    score = np.zeros(len(train))
    diagnostics = []
    ceiling = 1 / (.25 / np.bincount(classes)).sum()
    for label in (0, 1):
        mask = classes == label
        score[mask], info = potential(x[:len(train)][mask], x[len(train):][refs.y.to_numpy() == label])
        diagnostics.append(info)

    def weights(temp):
        p = np.zeros(len(train))
        for label in (0, 1):
            sub = score[classes == label]
            w = np.exp(-(sub - sub.min()) / temp)
            w = np.minimum(w / w.mean(), 20)
            p[classes == label] = .5 * w / w.sum()
        return p

    def residual(temp):
        p = weights(temp)
        return 1 / (p @ p) / ceiling - .43

    temp = brentq(residual, .001, 100., xtol=1e-12)
    p = weights(temp)
    assert abs(residual(temp)) < 1e-9 and p.min() > 0
    vectors = {"A": p, "F": p.copy()}
    for group in range(4):
        ix = np.flatnonzero(g == group)
        ordered = ix[np.lexsort((ids[ix], p[ix]))]
        vectors["F"][ordered] = p[ordered[::-1]]
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        shuffled = p.copy()
        for group in range(4):
            ix = np.flatnonzero(g == group)
            shuffled[ix] = rng.permutation(p[ix])
        vectors["B"+str(seed)] = shuffled
    for v in vectors.values():
        for group in range(4):
            assert np.array_equal(np.sort(v[g==group]), np.sort(p[g==group]))
    np.savez(D/"assignments.npz", **vectors, ids=ids, g=g, score=score)
    return dict(solver=diagnostics, Emax=ceiling, ESS=1/(p@p), temperature=temp,
                group_mass=np.bincount(g,weights=p).tolist(),
                tv_A={name:abs(v-p).sum()/2 for name,v in vectors.items()})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = partition(root)
    train_ref = pd.concat([rows[rows.split_name == s] for s in ("train","reference")])
    features = extract(root, train_ref)
    assert features.shape == (4895,2048) and np.isfinite(features).all()
    info = freeze(rows,features)
    info.update(feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                torch=str(torch.__version__), torchvision=str(torchvision.__version__))
    rows.to_csv(D/"manifest.csv", index=False)
    (D/"diagnostics.json").write_text(json.dumps(info,indent=2))
    print(info)
