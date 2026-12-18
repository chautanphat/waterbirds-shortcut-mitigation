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

