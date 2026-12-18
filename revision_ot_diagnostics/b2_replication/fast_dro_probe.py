"""Replay Fast-DRO loss weights on fixed B2 training batches and checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.models import resnet50

import fast_nicopp_facts_worker as worker
from fast_matrix_c_hard_worker import chi2_fast_dro_loss
from kaggle_inputs import input_files


SOURCE = Path(__file__).resolve().parent.parent
RHO = {"P0": 0.50, "P1": None}
SEEDS = tuple(range(41001, 41006))
ARMS = ("A", "B")
BATCH = 128
PANEL_RNG = 20261211
REPLAY_RHO = 0.50
CAP_TOLERANCE = 1e-10  # Fraction of total loss weight.
OUTDOOR_TAIL_FRACTION = 0.20


def locate_checkpoints(inputs, stages):
    paths = {}
    for kind, path in input_files(inputs, "best_validation.pt", set()):
        if kind != "probe":
            continue
        match = re.fullmatch(r"([AB])_s(4100[1-5])", path.parent.name)
        config_file = path.with_name("config.json")
        if not match or not config_file.is_file():
            continue
        arm, seed = match[1], int(match[2])
        config = json.loads(config_file.read_text())
        if config.get("ot_summary", {}).get("mode") != f"locked_assignment_{arm}" or config.get("seed") != seed:
            continue
        for stage in stages:
            if "fast_dro_rho" in config and config["fast_dro_rho"] == RHO[stage]:
                key = (stage, arm, seed)
                if key in paths:
                    raise ValueError(f"Attach only one resume output per stage. Duplicate checkpoint for {key}.")
                paths[key] = path
    missing = [(stage, arm, seed) for stage in stages for arm in ARMS for seed in SEEDS
               if (stage, arm, seed) not in paths]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} B2 checkpoints, starting with {missing[:3]}. "
            "Attach the P0/P1 Kaggle output directories containing runs/*/best_validation.pt and config.json. "
            "The small P0/P1 results ZIPs do not contain checkpoints."
        )
    return paths


def batch_panels(locked, batches):
    groups = locked["group_id"]
    p = locked["p"]
    group_mass = np.bincount(groups, weights=p)
    indices = [np.flatnonzero(groups == gid) for gid in range(len(group_mass))]
    for seed in SEEDS:
        rng = np.random.default_rng(np.random.SeedSequence([PANEL_RNG, seed]))
        group_draws = rng.choice(len(group_mass), size=(batches, BATCH), p=group_mass / group_mass.sum())
        uniform_draws = rng.random(group_draws.shape)
        panels = {}
        probabilities_by_panel = {"common": np.ones_like(p)}
        probabilities_by_panel.update({f"batch_{arm}": p[locked[f"{arm}{seed}"]] for arm in ARMS})
        for name, probabilities in probabilities_by_panel.items():
            panel = np.empty_like(group_draws)
            for gid, ids in enumerate(indices):
                select = group_draws == gid
                cdf = np.cumsum(probabilities[ids], dtype=np.float64)
                choices = np.searchsorted(cdf, uniform_draws[select] * cdf[-1], side="right")
                panel[select] = ids[choices]
            np.testing.assert_array_equal(groups[panel], group_draws)
            panels[name] = panel
        yield seed, panels


def loss_weights(loss_values):
    losses = torch.as_tensor(loss_values, dtype=torch.float64).requires_grad_()
    robust_loss, _, _ = chi2_fast_dro_loss(losses, REPLAY_RHO)
    q, = torch.autograd.grad(robust_loss, losses)
    q = q.detach().numpy()
    np.testing.assert_allclose(q.sum(), 1.0, atol=1e-9, rtol=0)
    if not np.isfinite(q).all() or q.min() < -1e-12:
        raise ValueError("Nonfinite or negative per-image loss weight")
    return q


def checkpoint_losses(path, stage, arm, seed, loader, device, locked):
    receipt = json.loads(path.with_name("validation_complete.json").read_text())
    actual = pd.read_csv(path.with_name("sampling_probabilities.csv"), float_precision="round_trip")
    np.testing.assert_array_equal(actual.img_id, locked["img_ids"])
    np.testing.assert_array_equal(actual.group_id, locked["group_id"])
    expected = locked["p"][locked[f"{arm}{seed}"]]
    np.testing.assert_allclose(actual.p, expected, atol=1e-15, rtol=1e-12)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if (cfg["seed"] != seed or cfg["fast_dro_rho"] != RHO[stage]
            or cfg["ot_summary"]["mode"] != f"locked_assignment_{arm}"
            or ckpt["epoch"] != receipt["best_epoch"] or receipt["epochs_completed"] != 100):
        raise ValueError(f"Unexpected checkpoint or receipt: {path}")
    model = resnet50(weights=None, num_classes=6).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    mean, std = [torch.tensor(v, device=device).view(1, 3, 1, 1)
                 for v in (worker.IMAGENET_MEAN, worker.IMAGENET_STD)]
    losses = []
    with torch.inference_mode():
        for images, y, _ in loader:
            x = worker.normalize_u8_batch(images.to(device, non_blocking=True), mean, std)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
            losses.append(F.cross_entropy(
                logits.float(), y.to(device, non_blocking=True), reduction="none",
            ).cpu().numpy())
    return np.concatenate(losses), int(receipt["best_epoch"])


def summarize(losses, panel, groups, airways_groups):
    in_batch = groups[panel]
    draw_mass = np.bincount(in_batch.ravel(), minlength=36) / in_batch.size
    batch_weights = np.stack([loss_weights(losses[indices]) for indices in panel])
    batch_dro_mass = np.stack([np.bincount(memberships, weights=q, minlength=36)
                               for memberships, q in zip(in_batch, batch_weights)])
    dro_mass = batch_dro_mass.mean(axis=0)
    by_group = pd.DataFrame(dict(group_id=np.arange(36), draw_share=draw_mass, dro_share=dro_mass,
                                 gain_pp=100 * (dro_mass - draw_mass)))

    airways_draw_share = np.isin(in_batch, airways_groups).mean(axis=1)
    airways_dro_share = batch_dro_mass[:, airways_groups].sum(axis=1)
    excess = airways_dro_share - airways_draw_share
    cap_active = excess > CAP_TOLERANCE
    # The cap constrains the aggregate airways mass. Only its positive excess is cut.
    caps = pd.DataFrame(dict(batch=np.arange(1, len(panel) + 1),
                             airways_draw_share=airways_draw_share, airways_dro_share=airways_dro_share,
                             cap_active=cap_active, cut_pp=100 * np.where(cap_active, excess, 0.0)))
    return by_group, caps, batch_weights


def outdoor_image_replay(panel, batch_weights, losses, inventory, panel_probabilities):
    n_batches, batch_size = panel.shape
    batch, slot = np.nonzero(np.isin(panel, inventory.index))
    image_rows = panel[batch, slot]
    q = batch_weights[batch, slot]
    draws = pd.DataFrame(dict(image_row=image_rows, batch=batch + 1, slot=slot + 1,
                              fast_dro_weight=q, loss_multiplier=batch_size * q))
    image_info = inventory.assign(panel_draw_probability=panel_probabilities,
                                 cross_entropy_loss=losses[inventory.index])
    totals = draws.groupby("image_row").agg(draw_count=("batch", "size"),
                                            mean_loss_multiplier=("loss_multiplier", "mean"),
                                            fast_dro_weight_sum=("fast_dro_weight", "sum"))
    images = image_info.join(totals)
    images["draw_count"] = images.draw_count.fillna(0).astype(int)
    images["mean_ce_mass"] = images.draw_count / panel.size
    images["fast_dro_mass"] = images.pop("fast_dro_weight_sum").fillna(0) / n_batches
    images["gain_pp"] = 100 * (images.fast_dro_mass - images.mean_ce_mass)
    draws = draws.join(image_info, on="image_row").drop(columns="image_row")
    return draws, images.reset_index(drop=True)


def replay_devices():
    count = min(2, torch.cuda.device_count()) if torch.cuda.is_available() else 0
    return [torch.device(f"cuda:{i}") for i in range(count)] or [torch.device("cpu")]


def replay_device(device, jobs, dataset, locked, airways_groups, outdoor_inventory):
    rows, cap_rows, outdoor_draws, outdoor_images, provenance = [], [], [], [], []
    loader = DataLoader(dataset, batch_size=64, shuffle=False, pin_memory=device.type == "cuda")
    outdoor_rows = outdoor_inventory.index.to_numpy()
    p = locked["p"]
    uniform_probability = p[outdoor_rows].sum() / len(outdoor_rows)
    with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        for stage, arm, seed, path, panels in jobs:
            started = perf_counter()
            losses, epoch = checkpoint_losses(path, stage, arm, seed, loader, device, locked)
            outdoor_probabilities = {"common": uniform_probability}
            outdoor_probabilities.update({f"batch_{a}": p[locked[f"{a}{seed}"][outdoor_rows]] for a in ARMS})
            for label, panel in panels.items():
                groups, caps, weights = summarize(losses, panel, locked["group_id"], airways_groups)
                draws, images = outdoor_image_replay(panel, weights, losses, outdoor_inventory,
                                                     outdoor_probabilities[label])
                identifiers = dict(fit_stage=stage, arm=arm, seed=seed, panel=label, checkpoint_epoch=epoch)
                rows.append(groups.assign(**identifiers))
                cap_rows.append(caps.assign(**identifiers))
                outdoor_draws.append(draws.assign(**identifiers))
                outdoor_images.append(images.assign(**identifiers))
            elapsed = perf_counter() - started
            provenance.append(dict(fit_stage=stage, arm=arm, seed=seed, sha256=worker.sha256_file(path),
                                   checkpoint_epoch=epoch, device=str(device), replay_seconds=round(elapsed, 2)))
            print(f"{device}: replayed {stage} {arm} {seed} in {elapsed:.1f} s", flush=True)
    return rows, cap_rows, outdoor_draws, outdoor_images, provenance


def main(inputs, image_root, output, stages, batches, check_only):
    paths = locate_checkpoints(inputs, stages)
    print(f"Checkpoint input OK: {len(paths)} A/B checkpoints for {', '.join(stages)}", flush=True)
    if check_only:
        return
    frame = pd.read_csv(SOURCE / "b2_manifest.csv").query("split_name == 'train'")
    group_info = frame[["group_id", "class_name", "context_name"]].drop_duplicates()
    airways_groups = group_info.loc[group_info.class_name == "airways", "group_id"].to_numpy()
    if len(airways_groups) != 6:
        raise ValueError("The locked B2 manifest must contain six airways groups.")
    outdoor_group = group_info.loc[(group_info.class_name == "airways") & (group_info.context_name == "outdoor"),
                                   "group_id"]
    if len(outdoor_group) != 1:
        raise ValueError("The locked B2 manifest must contain one airways/outdoor group.")
    image_paths = [str(image_root / path) for path in frame.img_path]
    ds = worker.AdaptiveRamDataset(image_paths, frame.y, frame.group_id, frame.img_id, is_train=False)
    with np.load(SOURCE / "assignments.npz", allow_pickle=False) as bundle:
        locked = {name: bundle[name] for name in bundle.files}
    np.testing.assert_array_equal(frame.img_id, locked["img_ids"])
    np.testing.assert_array_equal(frame.group_id, locked["group_id"])
    np.testing.assert_array_equal(frame.y, locked["y_train"])
    outdoor_rows = np.flatnonzero(locked["group_id"] == outdoor_group.item())
    outdoor_inventory = frame.iloc[outdoor_rows][["img_id", "img_path"]].set_axis(outdoor_rows)
    outdoor_inventory["poter_draw_probability"] = locked["p"][outdoor_rows]
    outdoor_inventory = outdoor_inventory.sort_values(["poter_draw_probability", "img_id"], ascending=[False, True])
    ranks = np.arange(1, len(outdoor_inventory) + 1)
    tail_count = int(np.ceil(OUTDOOR_TAIL_FRACTION * len(outdoor_inventory)))
    outdoor_inventory["poter_rank"] = ranks
    outdoor_inventory["poter_draw_band"] = np.select(
        [ranks <= tail_count, ranks > len(ranks) - tail_count], ["high", "low"], default="middle")
    devices = replay_devices()
    jobs = [(stage, arm, seed, paths[stage, arm, seed], panels)
            for index, (seed, panels) in enumerate(batch_panels(locked, batches))
            for stage in stages for arm in (ARMS if index % 2 == 0 else ARMS[::-1])]
    queues = [jobs[i::len(devices)] for i in range(len(devices))]
    allocation = ", ".join(f"{device}={len(queue)}" for device, queue in zip(devices, queues))
    print(f"Replay devices: {allocation} checkpoints", flush=True)
    rows, cap_rows, outdoor_draws, outdoor_images, provenance = [], [], [], [], []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(replay_device, device, queue, ds, locked, airways_groups, outdoor_inventory)
                   for device, queue in zip(devices, queues)]
        for future in futures:
            group_rows, batch_rows, image_draw_rows, image_rows, checkpoint_info = future.result()
            rows.extend(group_rows)
            cap_rows.extend(batch_rows)
            outdoor_draws.extend(image_draw_rows)
            outdoor_images.extend(image_rows)
            provenance.extend(checkpoint_info)
    by_group = pd.concat(rows, ignore_index=True).merge(group_info, on="group_id", validate="many_to_one")
    by_group = by_group.sort_values(["fit_stage", "seed", "arm", "panel", "group_id"])
    airways = by_group.query("class_name == 'airways'").groupby(
        ["fit_stage", "panel", "seed", "arm"])[["draw_share", "dro_share", "gain_pp"]].sum()
    paired = airways.gain_pp.unstack("arm").rename(columns={"A": "A_gain_pp", "B": "B_gain_pp"})
    paired["A_minus_B_gain_pp"] = paired["A_gain_pp"] - paired["B_gain_pp"]
    caps = pd.concat(cap_rows, ignore_index=True)
    cap_keys = ["fit_stage", "seed", "arm", "panel"]
    caps = caps[cap_keys + ["checkpoint_epoch", "batch", "airways_draw_share", "airways_dro_share",
                           "cap_active", "cut_pp"]].sort_values(cap_keys + ["batch"])
    cap_summary = caps.assign(active_cut_pp=caps.cut_pp.where(caps.cap_active)).groupby(cap_keys).agg(
        batches=("batch", "size"),
        active_batches=("cap_active", "sum"),
        mean_cut_pp=("cut_pp", "mean"),
        mean_cut_active_pp=("active_cut_pp", "mean"),
        max_cut_pp=("cut_pp", "max"),
    )
    cap_summary["active_pct"] = 100 * cap_summary.active_batches / cap_summary.batches
    image_draws = pd.concat(outdoor_draws, ignore_index=True).sort_values(cap_keys + ["batch", "slot"])
    images = pd.concat(outdoor_images, ignore_index=True).sort_values(cap_keys + ["poter_rank"])
    bands = images.assign(observed=images.draw_count.gt(0)).groupby(cap_keys + ["poter_draw_band"]).agg(
        images=("img_id", "size"),
        images_drawn=("observed", "sum"),
        draws=("draw_count", "sum"),
        mean_ce_mass=("mean_ce_mass", "sum"),
        fast_dro_mass=("fast_dro_mass", "sum"),
        mean_image_multiplier=("mean_loss_multiplier", "mean"),
    )
    bands["mean_draw_multiplier"] = bands.fast_dro_mass / bands.mean_ce_mass.where(bands.draws.gt(0))
    bands["gain_pp"] = 100 * (bands.fast_dro_mass - bands.mean_ce_mass)
    output.mkdir(parents=True, exist_ok=True)
    by_group.to_csv(output / "group_loss_weight_replay.csv", index=False)
    airways.reset_index().to_csv(output / "airways_loss_weight_replay.csv", index=False)
    paired.reset_index().to_csv(output / "airways_paired_gain.csv", index=False)
    caps.to_csv(output / "airways_cap_by_batch.csv", index=False)
    cap_summary.reset_index().to_csv(output / "airways_cap_summary.csv", index=False)
    image_draws.to_csv(output / "airways_outdoor_draws.csv", index=False)
    images.to_csv(output / "airways_outdoor_images.csv", index=False)
    bands.reset_index().to_csv(output / "airways_outdoor_sampling_bands.csv", index=False)
    (output / "probe_metadata.json").write_text(json.dumps(
        dict(batches=batches, batch_size=BATCH, panel_rng=PANEL_RNG, devices=[str(d) for d in devices],
             stages=stages, image_transform="deterministic evaluation crop on train images",
             panels={"common": "uniform within group", "batch_A": "A sampler within group",
                     "batch_B": "B sampler within group"},
             same_group_draws_across_panels=True, replay_rho=REPLAY_RHO,
             cap_rule="limit airways to its drawn image share", cap_tolerance=CAP_TOLERANCE,
             image_audit=dict(group_id=int(outdoor_group.item()), class_name="airways", context_name="outdoor",
                              images=len(outdoor_inventory), images_per_tail=tail_count,
                              tail_fraction=OUTDOOR_TAIL_FRACTION,
                              rank_by="original POTER draw probability descending, then image ID ascending",
                              multiplier="batch size times Fast-DRO loss weight"),
             checkpoints=provenance), indent=2), encoding="utf-8")
    print("A minus B on the same images (percentage points)")
    print(paired.groupby(["fit_stage", "panel"]).mean().round(3).to_string())
    print("Airways cap replay by checkpoint and batch panel (cuts in percentage points)")
    print(cap_summary.round(3).to_string(na_rep="n/a"))
    print("Airways/outdoor loss multipliers by original POTER sampling band (means across seeds)")
    band_cols = ["images_drawn", "mean_draw_multiplier", "mean_image_multiplier"]
    print(bands[band_cols].groupby(level=["fit_stage", "arm", "panel", "poter_draw_band"])
          .mean().round(3).to_string(na_rep="n/a"))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stages", choices=RHO, nargs="+", default=["P1"])
    parser.add_argument("--batches", type=int, default=128)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.batches < 1 or (args.images is None and not args.check_only):
        parser.error("Use at least one batch and pass --images for the replay.")
    main(args.checkpoints, args.images, args.output, args.stages, args.batches, args.check_only)
