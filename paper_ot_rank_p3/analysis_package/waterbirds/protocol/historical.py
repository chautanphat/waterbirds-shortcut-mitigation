import torch, torchvision, numpy as np, random, io, pathlib, hashlib
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T2
import torch.nn as nn
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tensor_train_transform(augment: bool):
    if not augment:
        return T2.CenterCrop(224)
    return T2.Compose([
        T2.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.75, 1.3333333333333333), antialias=True),
        T2.RandomHorizontalFlip(p=0.5),
    ])


def normalize_u8_batch(x_u8: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return x_u8.float().div_(255.0).sub_(mean).div_(std)


def make_resnet50(device: torch.device, num_classes: int) -> nn.Module:
    try:
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    except AttributeError:
        model = torchvision.models.resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)

def _decode_rgb_256_path(fp: str) -> np.ndarray:
    with Image.open(fp) as im:
        img = im.convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def _decode_rgb_256_bytes(raw: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as im:
        img = im.convert("RGB")
        if img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


class AdaptiveRamDataset(Dataset):
    """Stores decoded uint8 tensors in RAM for <=16k images, or raw JPEG bytes in RAM for >16k images."""

    def __init__(self, paths, ys, gs, img_ids, is_train: bool, tfm=None, ram_tensor_limit: int = 16000):
        self.ys = np.asarray(ys, dtype=np.int64)
        self.gs = np.asarray(gs, dtype=np.int64)
        self.img_ids = np.asarray(img_ids, dtype=np.int64)
        self.is_train = is_train
        self.tfm = tfm
        self.mode = "tensor" if len(paths) <= ram_tensor_limit else "bytes"
        if self.mode == "tensor":
            side = 256 if is_train else 224
            arr = np.empty((len(paths), 3, side, side), dtype=np.uint8)
            for i, p in enumerate(paths):
                hwc = _decode_rgb_256_path(p)
                if not is_train:
                    hwc = hwc[16:240, 16:240, :]
                arr[i] = np.transpose(hwc, (2, 0, 1))
            self.imgs = torch.from_numpy(arr)
            self.raw_bytes = None
        else:
            self.imgs = None
            self.raw_bytes = [pathlib.Path(p).read_bytes() for p in paths]

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, idx):
        if self.mode == "tensor":
            x = self.imgs[idx]
        else:
            hwc = _decode_rgb_256_bytes(self.raw_bytes[idx])
            if not self.is_train:
                hwc = hwc[16:240, 16:240, :]
            x = torch.from_numpy(np.transpose(hwc, (2, 0, 1)).copy())
        if self.tfm is not None:
            x = self.tfm(x)
        elif x.shape[1] != 224 or x.shape[2] != 224:
            x = x[:, 16:240, 16:240]
        return x, int(self.ys[idx]), int(self.gs[idx])

def chi2_fast_dro_loss(per_sample_loss: torch.Tensor, rho: float):
    """Exact O(B log B) dual solver for chi^2-DRO (Levy et al., NeurIPS 2020).

    Solves:
        min_{eta in R}  eta + sqrt(1 + 2*rho) * sqrt( (1/B) * sum_i [l_i - eta]_+^2 )
    corresponding to sup_{p in Delta_B, 0.5 * D_{chi^2}(p || u) <= rho} sum_i p_i l_i
    (normalized batch ESS/B >= 1 / (1 + 2*rho)).

    Uses shift-invariant float64 arithmetic for the 1D dual solve to prevent
    catastrophic cancellation on large/near-constant losses, and handles tied
    maxima explicitly when uniform mass over tied maxima fits inside the chi^2 ball.
    """
    if rho <= 0.0:
        return per_sample_loss.mean(), 1.0, 1.0

    B = int(per_sample_loss.numel())
    if B <= 1:
        return per_sample_loss.mean(), 1.0, 1.0

    c = float(np.sqrt(1.0 + 2.0 * float(rho)))
    loss_f64 = per_sample_loss.double()
    if not bool(torch.isfinite(loss_f64).all().item()):
        # Preserve NaN/Inf cleanly so FP16 GradScaler can skip the step without crashing.
        return per_sample_loss.mean(), 0.0, 0.0

    early_mode = None
    q_max = None
    m_max = 0
    with torch.no_grad():
        v_raw, _ = torch.sort(loss_f64.detach(), descending=True)
        v0 = v_raw[0]
        span = float((v0 - v_raw[-1]).item())
        if span <= 1e-12 * max(1.0, abs(float(v0.item()))):
            early_mode = "constant"
        else:
            tol_max = 1e-12 * max(1.0, abs(float(v0.item())))
            max_mask = (v0 - loss_f64.detach()) <= tol_max
            m_max = int(max_mask.sum().item())
            if m_max > 0 and (float(B) / float(m_max) - 1.0) <= 2.0 * float(rho) + 1e-12:
                early_mode = "tied_maxima"
                q_max = max_mask.to(per_sample_loss.dtype) / float(m_max)
            else:
                v = v_raw - v0  # v[0] == 0.0, all v <= 0.0
                ks = torch.arange(1, B + 1, device=v.device, dtype=torch.float64)
                s1 = torch.cumsum(v, dim=0)
                s2 = torch.cumsum(v * v, dim=0)
                mu = s1 / ks
                var = torch.clamp(s2 / ks - mu * mu, min=0.0)
                denom = (c * c) * (ks / float(B)) - 1.0
                valid_k = denom > 1e-12
                z = torch.sqrt(torch.where(valid_k, var / torch.clamp(denom, min=1e-12), torch.zeros_like(var)))
                eta_cand = mu - z
                lower = torch.empty_like(v)
                lower[:-1] = v[1:]
                lower[-1] = -1e300
                in_interval = valid_k & (eta_cand <= v + 1e-9 * max(1.0, span)) & (eta_cand >= lower - 1e-9 * max(1.0, span))
                if torch.any(in_interval):
                    idx = int(torch.nonzero(in_interval, as_tuple=False)[0].item())
                    eta_shift = eta_cand[idx]
                else:
                    cands = eta_cand[valid_k]
                    if cands.numel() == 0:
                        eta_shift = v[-1]
                    else:
                        diffs = torch.relu(v[None, :] - cands[:, None])
                        vals = cands + c * torch.sqrt((diffs * diffs).mean(dim=1))
                        eta_shift = cands[int(torch.argmin(vals).item())]

                eta_star = v0 + eta_shift
                pos = torch.relu(v - eta_shift)
                active_frac = float((pos > 0).double().mean().item())
                w_eff = pos / (pos.sum() + 1e-30)
                batch_ess_ratio = float(1.0 / (float(B) * float((w_eff * w_eff).sum().item()) + 1e-30))

    if early_mode == "constant":
        return per_sample_loss.mean(), 1.0, 1.0
    if early_mode == "tied_maxima":
        frac = float(m_max) / float(B)
        return (q_max * per_sample_loss).sum(), frac, frac

    # Compute exact shift-invariant excess in float64 (preserving autograd to per_sample_loss)
    excess = torch.relu((loss_f64 - v0) - eta_shift)
    mean_sq = (excess * excess).mean()
    if float(mean_sq.detach().item()) <= 0.0:
        return per_sample_loss.mean(), 1.0, 1.0
    loss_out = eta_star + c * torch.sqrt(mean_sq)
    return loss_out.to(per_sample_loss.dtype), active_frac, batch_ess_ratio
