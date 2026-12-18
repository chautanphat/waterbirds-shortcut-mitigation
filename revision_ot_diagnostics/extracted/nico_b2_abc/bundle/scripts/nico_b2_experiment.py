"""Two-GPU execution and evaluation for the locked NICO++ B2 experiment."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import torchvision
import fast_nicopp_facts_worker as worker
from ot_reweight import compute_ot_potentials, compute_global_auto_ess_weights, compute_auto_ess_weights

SEEDS = (1, 2, 3)
TAU = 0.43
COUNTS = np.array([2400, 1200, 200, 400, 400, 800])
CEILING = len(COUNTS)**2 / (COUNTS.sum() * (1 / COUNTS).sum())
E1_ZIP = "NICO_B2_E1_results.zip"
ROAD_ZIP = "BlockC_TruckRare_Temperature9.zip"
GRID_RULE = "Keep the transferred T. On the log2 grid -2 to 3 in 0.25 steps, select the closest achieved normalized ESS to 0.30, then 0.80. Exclude chosen Ts within 0.20 log2 units. Break ties by smaller T."

def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf8")
    tmp.replace(path)

def attached(filename, marker, names):
    """Kaggle mounts notebook outputs as ZIP files or auto-extracted directories."""
    roots = [Path("/kaggle/working"), Path("/kaggle/input")]
    for root in roots:
        for file in sorted(root.rglob(filename)):
            with ZipFile(file) as z:
                return {name: z.read(name) for name in names}
        for file in sorted(root.rglob(Path(marker).name)):
            base = file.parents[len(Path(marker).parts)-1]
            if file == base / marker and all((base / n).is_file() for n in names):
                return {n: (base / n).read_bytes() for n in names}
    raise FileNotFoundError(f"Add Input → attach the Kaggle output containing {filename}, then Run All.")

def road_choice():
    key = "summaries/selected_temperature.json"
    prot = "summaries/protocol.json"
    val = "summaries/validation_per_seed.csv"
    files = attached(ROAD_ZIP, key, [key, prot, val])
    choice, plan = json.loads(files[key]), json.loads(files[prot])
    if (sha256(files[prot]).hexdigest() != choice["protocol_sha256"] or
        sha256(files[val]).hexdigest() != choice["validation_table_sha256"] or
        plan["temperatures"] != [1, 2, 4] or plan["seeds"] != list(SEEDS) or
        plan["split"]["worker_metadata_sha256"] != "f7ca4dd7bd5efe1f3ef33402ce4804f65ba77fb49d11aa3c3a166fbd812ddef7"):
        raise ValueError("Block C selection is from a different protocol")
    rows = pd.read_csv(BytesIO(files[val]))
    t = rank_temperatures(rows, [1, 2, 4], epochs=300, group_size=30, total=960).iloc[0].temperature
    if choice["temperature"] != t:
        raise ValueError("Block C temperature disagrees with the validation ledger")
    return float(t), choice

def rank_temperatures(rows, temps, epochs, group_size, total):
    pairs = sorted(zip(rows.temperature, rows.seed))
    if pairs != sorted((t, s) for t in temps for s in SEEDS) or not rows.epochs_completed.eq(epochs).all():
        raise ValueError("Incomplete or duplicate validation grid")
    if not np.isfinite(rows[["val_wga", "val_avg"]]).all().all():
        raise ValueError("Invalid validation metric")
    frame = rows.assign(worst=(rows.val_wga*group_size/100).round().astype(int),
                        correct=(rows.val_avg*total/100).round().astype(int))
    return frame.groupby("temperature", as_index=False).agg(
        sum_worst=("worst","sum"), sum_correct=("correct","sum"),
        mean_val_wga=("val_wga","mean"), mean_val_avg=("val_avg","mean")).sort_values(
            ["sum_worst","sum_correct","temperature"], ascending=[False, False, True])

def b2_grid(scores, labels, transfer):
    selected = [transfer]
    curve = {}
    for temp in 2.0**np.arange(-2, 3.01, 0.25):
        w, _ = compute_global_auto_ess_weights(scores, labels, fixed_temperature=temp)
        curve[float(temp)] = w.sum()**2/(len(w)*(w@w)*CEILING)
    for target in (0.30, 0.80):
        options = [t for t in curve if all(abs(np.log2(t/x)) >= .20 for x in selected)]
        selected.append(min(options, key=lambda t: (abs(curve[t]-target), t)))
    return selected, curve

def prepare(stage, work, design, canonical, recovery=None):
    device_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(device_names) != 2 or any("T4" not in n.upper() for n in device_names):
        raise RuntimeError(f"Kaggle cấp {device_names}. Chọn Settings → Accelerator → GPU T4 ×2.")
    output = work/"export"
    output.mkdir(parents=True, exist_ok=True)
    digest = worker.sha256_file(canonical)
    if digest != design["b2_manifest_sha256"]:
        raise ValueError("B2 manifest lock mismatch")
    scores_path = (recovery or output)/"b2_ot_scores.npz"
    source_choice = None
    prior = None
    if stage == "E2":
        transfer, source_choice = road_choice()
        prior = attached(E1_ZIP, "b2_protocol.json", ["b2_protocol.json","b2_ot_scores.npz","b2_manifest.csv","test_results.csv"])
        orig = json.loads(prior["b2_protocol.json"])
        if (orig["stage"] != "E1" or orig["design"] != design or
                sha256(prior["b2_ot_scores.npz"]).hexdigest() != orig["scores_sha256"] or
                sha256(prior["b2_manifest.csv"]).hexdigest() != digest):
            raise ValueError("E1 output does not match the locked B2 design")
        scores_path.write_bytes(prior["b2_ot_scores.npz"])
    train_root = worker.ensure_nicopp_track1_extracted(work/"images")
    if recovery:
        stable = work/"train_location"
        if stable.is_symlink() and stable.resolve() != train_root.resolve():
            stable.unlink()
        if not stable.exists():
            stable.symlink_to(train_root.resolve(), target_is_directory=True)
        train_root = stable
    df = pd.read_csv(canonical)
    df["img_path"] = [str(train_root / rel) for rel in df["img_path"]]
    missing = [p for p in df.img_path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} B2 images, first: {missing[0]}")
    live = work/"runtime_manifest.csv"
    df.to_csv(live, index=False, lineterminator="\n")
    tr = df[df.split_name=="train"]
    refs = df[(df.split_name=="val_ref") & (df.role=="C")]
    if not scores_path.is_file():
        feature = worker.extract_nicopp_feature_cache(live, work/"features.pt")
        blob = torch.load(feature, map_location="cpu", weights_only=False)
        if (blob["manifest_sha256"] != worker.sha256_file(live) or
            not np.array_equal(blob["g_train"],tr.group_id) or not np.array_equal(blob["g_val"],refs.group_id)):
            raise ValueError("Feature cache mismatch")
        f = compute_ot_potentials(blob["X_train"],blob["y_train"],blob["X_val"],blob["y_val"],reg_scale=.03,device="cuda:0")
        with scores_path.with_suffix(".tmp").open("wb") as out:
            np.savez_compressed(out, img_ids=tr.img_id, y_train=tr.y, f_star=f, manifest=digest)
        scores_path.with_suffix(".tmp").replace(scores_path)
        del blob
        torch.cuda.empty_cache()
    with np.load(scores_path, allow_pickle=False) as blob:
        ids,y,f = (blob[k] for k in ("img_ids","y_train","f_star"))
        if (str(blob["manifest"]) != digest or not np.array_equal(ids,tr.img_id) or not np.array_equal(y,tr.y)
                or f.shape != y.shape or not np.isfinite(f).all()):
            raise ValueError("Frozen OT score IDs/order or manifest mismatch")
    score_cache = work/"scores.pt"
    torch.save(dict(img_ids=ids,y_train=y,f_star=f,manifest_sha256=worker.sha256_file(live)),score_cache)
    arms = {"nominal": ("--global-auto-ess-tau", TAU), "matched": ("--global-auto-ess-tau", TAU*CEILING),
            "perclass": ("--auto-ess-tau", TAU)}
    curve = {}
    if stage == "E2":
        grid,curve = b2_grid(f,y,transfer)
        arms = dict(zip(("transfer","sharp_candidate","flat_candidate"), [("--fixed-temperature",t) for t in grid]))
    diag = {}
    for arm,(flag,value) in arms.items():
        if flag=="--auto-ess-tau":
            w,info = compute_auto_ess_weights(f,y,target_ess_ratio=value)
            reached = all(v["target_reached"] for v in info["per_class"].values())
        elif flag=="--global-auto-ess-tau":
            w,info = compute_global_auto_ess_weights(f,y,target_ess_ratio=value)
            reached = info["target_reached"]
        else:
            w,info = compute_global_auto_ess_weights(f,y,fixed_temperature=value)
            reached = True
        if not reached or not np.allclose(np.bincount(y,weights=w/w.sum()),[1/6]*6):
            raise RuntimeError(f"{arm}: requested calibration infeasible on observed scores: {info}")
        diag[arm] = info
    protocol = dict(stage=stage, design=design, arms=arms, seeds=SEEDS, epochs=100,
                    score_rule=GRID_RULE, grid_curve=curve, diagnostics=diag, source_selection=source_choice,
                    scores_sha256=worker.sha256_file(scores_path),
                    worker_sha256=worker.sha256_file(Path(worker.__file__)), checkpoint="Max Val WGA, then Avg, then earliest",
                    tuning="Max sum of worst correct counts, then total correct, then lower T")
    prot = (recovery or output)/"b2_protocol.json"
    if prot.exists() and json.loads(prot.read_text()) != json.loads(json.dumps(protocol)):
        raise ValueError("Protocol changed since the previous fit. Use a fresh session.")
    write_json(prot, protocol)
    if recovery:
        (output/prot.name).write_bytes(prot.read_bytes())
        (output/scores_path.name).write_bytes(scores_path.read_bytes())
    (output/"b2_manifest.csv").write_bytes(canonical.read_bytes())
    print("Locked:", stage, arms, "GPUs:",device_names,flush=True)
    return arms, live, score_cache, prior

def train(work, arms, manifest, cache, recovery=None):
    pending = Queue()
    for seed in SEEDS:
        for arm in arms:
            pending.put((arm,seed))
    def fit(gpu):
        while True:
            try: arm,seed = pending.get_nowait()
            except Empty: return
            run = work/"runs"/f"{arm}_s{seed}"
            marker = run/"validation_complete.json"
            flag,value = arms[arm]
            if marker.is_file():
                row = json.loads(marker.read_text())
                if (row["seed"] == seed and row["epochs_completed"] == 100 and
                    row["config"][flag[2:].replace("-","_")] == value and
                    all((run/name).is_file() for name in ("best_validation.pt","val.csv","sampling_probabilities.csv"))):
                    continue
                raise ValueError(f"Invalid completed run: {run}")
            cmd = [sys.executable,"-u",worker.__file__,"--method","poter","--manifest",str(manifest),
                   "--run-dir",str(run),"--cache",str(cache),"--seed",str(seed),"--epochs","100","--batch-size","128",
                   "--lr","1e-5","--weight-decay","1","--clip-cap","20","--reg-scale","0.03","--fast-dro-rho","0.50",
                   "--eval-every","1","--validation-only",flag,str(value)]
            print(f"GPU {gpu}: {arm} seed {seed}",flush=True)
            if recovery:
                cmd.extend(["--resume-key", worker.sha256_file(recovery/"b2_protocol.json")])
            subprocess.run(cmd,env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu)},check=True)
            if not marker.is_file(): raise RuntimeError(f"Missing validation receipt: {run}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(fit,g) for g in (0,1)]
        for job in futures: job.result()

def finish(stage, work, arms, manifest, prior):
    output = work/"export"
    receipts = []
    for arm,(_,v) in arms.items():
        for seed in SEEDS:
            run = work/"runs"/f"{arm}_s{seed}"
            row = json.loads((run/"validation_complete.json").read_text())
            cfg = row.pop("config")
            if row["epochs_completed"] != 100 or cfg["manifest_sha256"] != worker.sha256_file(manifest):
                raise ValueError(f"Incomplete or incompatible run: {run}")
            receipts.append(dict(arm=arm,temperature=v if stage=="E2" else None,**row))
    validation = pd.DataFrame(receipts)
    validation.to_csv(output/"validation_summary.csv",index=False)
    evaluated = list(arms)
    if stage=="E2":
        temperatures = [v for _,v in arms.values()]
        ranking = rank_temperatures(validation,temperatures,100,10,360)
        winner = next(a for a,(_,v) in arms.items() if v == ranking.iloc[0].temperature)
        ranking.to_csv(output/"temperature_tuning_summary.csv",index=False)
        write_json(output/"b2_selection.json",dict(winner=winner,temperature=arms[winner][1],
                   validation_sha256=worker.sha256_file(output/"validation_summary.csv")))
        evaluated = list(dict.fromkeys(["transfer",winner]))
    df = pd.read_csv(manifest)
    tst = df[df.split_name=="test"]
    if len(tst)!=1800 or not np.all(np.bincount(tst.group_id)==50): raise ValueError("B2 test split mismatch")
    ds = worker.AdaptiveRamDataset(tst.img_path,tst.y,tst.group_id,tst.img_id,is_train=False)
    loader = DataLoader(ds,batch_size=256,num_workers=2 if os.name!="nt" else 0,shuffle=False,pin_memory=True)
    device = torch.device("cuda:0")
    mean,std = [torch.tensor(v,device=device).view(1,3,1,1) for v in (worker.IMAGENET_MEAN,worker.IMAGENET_STD)]
    role = df.groupby("group_id").role.first().to_dict()
    metrics = []
    for arm in evaluated:
        for seed in SEEDS:
            run = work/"runs"/f"{arm}_s{seed}"
            ckpt = torch.load(run/"best_validation.pt", map_location="cpu",weights_only=False)
            rec = validation[(validation.arm==arm)&(validation.seed==seed)].iloc[0]
            assert ckpt["epoch"]==rec.best_epoch and ckpt["config"]["seed"]==seed
            model = torchvision.models.resnet50(weights=None,num_classes=6).to(device)
            model.load_state_dict(ckpt["model"])
            out = worker.evaluate_split(model,loader,36,role,device,mean,std,use_amp=True)
            pd.DataFrame(dict(img_id=tst.img_id,y_true=out["y"],group_id=out["g"],y_pred=out["pred"],
                              correct=out["pred"]==out["y"])).to_csv(run/"test_predictions.csv",index=False)
            result = dict(arm=arm,seed=seed,best_epoch=int(rec.best_epoch),test_avg=out["overall"],test_wga=out["wga"],
                          worst4=float(np.mean(sorted(out["per_group"])[:4])),worst_group=int(out["worst_group_id"]))
            write_json(run/"test_eval.json", dict(**result,per_group=out["per_group"]))
            metrics.append(result)
            del model,ckpt
    measured = pd.DataFrame(metrics)
    measured.to_csv(output/"test_results.csv",index=False)
    comparisons=[("matched","nominal"),("perclass","nominal")]
    if stage=="E2":
        measured=pd.concat([measured,pd.read_csv(BytesIO(prior["test_results.csv"]))],ignore_index=True)
        comparisons=[("matched","transfer"),("matched",winner),(winner,"transfer")]
    pairs=[]
    for i,(a,b) in enumerate(comparisons):
        left=measured[measured.arm==a].set_index("seed").loc[list(SEEDS)]
        right=measured[measured.arm==b].set_index("seed").loc[list(SEEDS)]
        for seed in SEEDS:
            pairs.append(dict(contrast=(["matched_minus_nominal","perclass_minus_nominal"] if stage=="E1" else
                              ["matched_minus_transferred","matched_minus_local_winner","local_winner_minus_transferred"])[i],
                              left=a,right=b,seed=seed,wga_pp=left.loc[seed,"test_wga"]-right.loc[seed,"test_wga"],
                              avg_pp=left.loc[seed,"test_avg"]-right.loc[seed,"test_avg"]))
    paired=pd.DataFrame(pairs)
    paired.to_csv(output/"paired_contrasts.csv",index=False)
    dest=Path("/kaggle/working")/(E1_ZIP if stage=="E1" else "NICO_B2_E2_results.zip")
    with ZipFile(dest.with_suffix(".tmp"),"w",ZIP_DEFLATED) as archive:
        for f in sorted(output.iterdir()):
            if f.is_file(): archive.write(f,f.name)
        for f in sorted((work/"runs").glob("*/*")):
            if f.suffix in {".csv",".json"}: archive.write(f,f.relative_to(work).as_posix())
    dest.with_suffix(".tmp").replace(dest)
    print(paired.groupby("contrast")[["wga_pp","avg_pp"]].mean().round(3))
    print("Completed 9 fits:",dest)



def evaluate_checkpoints(work, manifest, validation, evaluated, seeds):
    df = pd.read_csv(manifest)
    tst = df[df.split_name=="test"]
    if len(tst)!=1800 or not np.all(np.bincount(tst.group_id)==50): raise ValueError("B2 test split mismatch")
    ds = worker.AdaptiveRamDataset(tst.img_path,tst.y,tst.group_id,tst.img_id,is_train=False)
    loader = DataLoader(ds,batch_size=256,num_workers=2 if os.name!="nt" else 0,shuffle=False,pin_memory=True)
    device = torch.device("cuda:0")
    mean,std = [torch.tensor(v,device=device).view(1,3,1,1) for v in (worker.IMAGENET_MEAN,worker.IMAGENET_STD)]
    role = df.groupby("group_id").role.first().to_dict()
    metrics = []
    for arm in evaluated:
        for seed in seeds:
            run = work/"runs"/f"{arm}_s{seed}"
            ckpt = torch.load(run/"best_validation.pt", map_location="cpu",weights_only=False)
            rec = validation[(validation.arm==arm)&(validation.seed==seed)].iloc[0]
            assert ckpt["epoch"]==rec.best_epoch and ckpt["config"]["seed"]==seed
            model = torchvision.models.resnet50(weights=None,num_classes=6).to(device)
            model.load_state_dict(ckpt["model"])
            out = worker.evaluate_split(model,loader,36,role,device,mean,std,use_amp=True)
            pd.DataFrame(dict(img_id=tst.img_id,y_true=out["y"],group_id=out["g"],y_pred=out["pred"],
                              correct=out["pred"]==out["y"])).to_csv(run/"test_predictions.csv",index=False)
            result = dict(arm=arm,seed=seed,best_epoch=int(rec.best_epoch),test_avg=out["overall"],test_wga=out["wga"],
                          worst4=float(np.mean(sorted(out["per_group"])[:4])),worst_group=int(out["worst_group_id"]))
            write_json(run/"test_eval.json", dict(**result,per_group=out["per_group"]))
            metrics.append(result)
            del model,ckpt
    return pd.DataFrame(metrics)
