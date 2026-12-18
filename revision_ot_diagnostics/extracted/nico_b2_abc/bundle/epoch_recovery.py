"""Epoch-boundary recovery for the Kaggle validation-only POTER runs."""
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def atomic_save(value, path):
    temp = path.with_suffix(".part")
    torch.save(value, temp)
    os.replace(temp, path)


def recovery_folder(work, output, inputs, name):
    """Import one saved run directory without overwriting newer local progress."""
    root = output / name
    marker = name + ".ready"
    if not (root / marker).exists():
        sources = list(inputs.rglob(marker))
        if len(sources) > 1:
            raise ValueError(f"Attach only one previous {name} output.")
        root.mkdir(exist_ok=True, parents=True)
        if sources:
            source = sources[0].parent
            for path in source.rglob("*"):
                if path.is_file() and path.name != marker and path.suffix not in {".part", ".tmp"}:
                    target = root / path.relative_to(source)
                    target.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(path, target)
        (root / marker).write_text("1\n", encoding="ascii")
    (root / "runs").mkdir(exist_ok=True)
    link = work / "runs"
    if not link.exists():
        link.symlink_to((root / "runs").resolve(), target_is_directory=True)
    if link.resolve() != (root / "runs").resolve():
        raise RuntimeError(f"Unexpected run directory: {link}")
    return root


class EpochRecovery:
    def __init__(self, directory, key, cfg, model, optimizer, scaler, device):
        self.directory = directory
        self.path = directory / "training_resume.pt"
        self.identity = [key, directory.name, cfg["seed"], cfg["epochs"], cfg.get("fixed_temperature"),
                         cfg.get("global_auto_ess_tau"), cfg.get("auto_ess_tau")]
        self.model, self.optimizer, self.scaler = model, optimizer, scaler
        self.device = device

    def restore(self):
        if not self.path.exists():
            return None
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        if state["identity"] != self.identity:
            raise RuntimeError(f"Checkpoint protocol mismatch in {self.directory}")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        best = state["best"]
        atomic_save(best, self.directory / "best_validation.pt")
        random.setstate(state["python_rng"])
        name, keys, pos, has_gauss, cached = state["numpy_rng"]
        np.random.set_state((name, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], self.device)
        print(f"RESUME {self.directory.name} after epoch {state['next_epoch']}", flush=True)
        return (state["next_epoch"], state["history"], state["times"], best["epoch"],
                best["val_wga"], best["val_avg"], state["elapsed"])

    def save(self, next_epoch, history, times, elapsed):
        name, keys, pos, has_gauss, cached = np.random.get_state()
        best = torch.load(self.directory / "best_validation.pt", map_location="cpu", weights_only=True)
        atomic_save(dict(identity=self.identity, next_epoch=next_epoch, model=self.model.state_dict(),
                         optimizer=self.optimizer.state_dict(), scaler=self.scaler.state_dict(), best=best,
                         history=history, times=times, elapsed=elapsed, python_rng=random.getstate(),
                         numpy_rng=(name, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached),
                         torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device)
                         if self.device.type == "cuda" else None), self.path)
        print(f"CHECKPOINT {self.directory.name}: {next_epoch} epochs -> {self.path}", flush=True)

