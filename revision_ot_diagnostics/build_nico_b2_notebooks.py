"""Freeze B2 from the archived image manifest and embed it and the exact worker in Kaggle notebooks."""
import ast
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
from build_p1_notebooks import md, code

ROOT = Path(__file__).resolve().parents[1]
POTER = ROOT/"baselines/poter"
PARENT = ROOT/"results/dual_chi2/external_nicopp95_gateb1/nicopp95_facts_split_manifest.csv"
PARENT_SHA = "3c98c364fc076a58f5aa80d0f5be45cae2dd8f521b9a3e54e1532e5fe01dc0b1"
COUNTS = [2400,1200,200,400,400,800]
NAMES = {"E1":"OTDiag_E1_NICO_B2_12x_9runs_2xT4","E2":"OTDiag_E2_NICO_B2_TransferTune_9runs_2xT4"}
ROAD = ROOT/"notebooks/OTDiag_BlockC_TruckRare_TuneTemperature_9runs_2xT4.ipynb"

def freeze(prefix_key="B2-v1:20261208:"):
    assert sha256(PARENT.read_bytes()).hexdigest()==PARENT_SHA
    parent=pd.read_csv(PARENT)
    prefix="/kaggle/working/nicopp_data/public_dg_0416/train/"
    assert parent.img_path.str.startswith(prefix).all()
    parent["img_path"]=parent.img_path.str.slice(len(prefix))
    assert parent.img_path.is_unique and parent.img_id.is_unique
    tr=parent[parent.split_name=="train"]
    kept=[parent[parent.split_name!="train"],tr[tr.role=="C"]]
    for y,n in enumerate(COUNTS):
        aligned=tr[(tr.y==y)&(tr.role=="A")].copy()
        aligned["rank"]=aligned.img_path.map(lambda p:sha256((prefix_key+p).encode()).hexdigest())
        need=n-len(tr[(tr.y==y)&(tr.role=="C")])
        assert 0<need<=len(aligned)
        kept.append(aligned.sort_values(["rank","img_id"]).iloc[:need].drop(columns="rank"))
    df=pd.concat(kept).sort_values("img_id")
    train=df[df.split_name=="train"]
    assert train.groupby("y").size().tolist()==COUNTS
    assert df.groupby("split_name").size().to_dict()==dict(train=5400,val_ref=360,val_select=360,test=1800)
    assert len(df[(df.split_name=="val_ref")&(df.role=="C")])==300
    counts=train.groupby(["y","spurious"]).size().unstack()
    assert counts.shape==(6,6) and counts.min().min()==8 and counts.max().sum()==4930
    data=df.to_csv(index=False,lineterminator="\n").encode()
    design=dict(parent_sha256=PARENT_SHA,b2_manifest_sha256=sha256(data).hexdigest(),
                class_counts=COUNTS,selection=f"all conflicting train cells; SHA256({prefix_key} + relative path) rank within aligned class",
                train_cell_counts=counts.values.tolist(),class_mass="uniform",clip_cap=20,reg_scale=.03,
                fast_dro_rho=.5,batch_size=128,lr=1e-5,wd=1.,epochs=100,seeds=[1,2,3])
    return data,design

def main(stages=None):
    data,design=freeze()
    src=io.BytesIO()
    with ZipFile(src,"w",ZIP_DEFLATED) as z:
        for name in ["epoch_recovery.py","ot_reweight.py","scripts/fast_matrix_c_hard_worker.py","scripts/fast_nicopp_facts_worker.py"]:
            z.write(POTER/name,name)
        z.write(Path(__file__).with_name("nico_b2_experiment.py"),"scripts/nico_b2_experiment.py")
        z.writestr("b2_manifest.csv",data)
    payload=base64.b64encode(src.getvalue()).decode()
    metadata=json.loads(ROAD.read_text(encoding="utf8"))["metadata"]
    for stage,name in NAMES.items():
        if stages and stage not in stages:
            continue
        info=("Nominal, matched và per-class, mỗi nhánh 3 seed. Notebook này chạy độc lập với RoadVehicles. "
              "Kết quả, OT scores và manifest được lưu trong NICO_B2_E1_results.zip."
              if stage=="E1" else
              "Gắn cả hai output BlockC_TruckRare_Temperature9.zip và NICO_B2_E1_results.zip qua Add Input. "
              "Notebook lấy T thắng từ validation Block C, dùng hai mức T bổ sung xác định từ OT scores training B2 và chạy 9 lượt. "
              "Sau khi chọn bằng validation, đánh giá test cho T chuyển từ Block C và T thắng trên B2. "
              "Hai lựa chọn trùng nhau dùng chung checkpoint. Kết quả nằm trong NICO_B2_E2_results.zip.")
        if stage == "E1":
            info += " Checkpoint mỗi 10 epoch nằm trong /kaggle/working/OTDiag_E1_resume/. Để phục hồi ở phiên mới, gắn output đã lưu chứa đầy đủ thư mục này và input ảnh rồi Run All."
        cells=[md(f"""# {stage} · NICO++ B2 12× · 9 lượt trên T4 ×2

{info}

Bấm **Run All**. Dùng input NICO++ Track-1 cũ nếu đã có (ảnh đã giải nén hoặc track_1.zip). Nếu thiếu, chương trình sẽ tải Track-1 qua Internet. Mỗi GPU train một seed/nhánh độc lập. Mỗi lượt 100 epoch. Khi chạy lại trong cùng phiên, các lượt đã hoàn tất sẽ được dùng lại.
"""),code(f"""from pathlib import Path
import base64, io, sys, zipfile
import torch

STAGE = {stage!r}
if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(g).upper() for g in range(2)):
    raise RuntimeError("Kaggle Settings → Accelerator → GPU T4 ×2, sau đó Run All.")
WORK = Path("/kaggle/temp") / (("otdiag_b2_v2_" if STAGE == "E1" else "otdiag_b2_v1_") + STAGE.lower())
SOURCE = WORK / "source"
SOURCE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as bundle:
    bundle.extractall(SOURCE)
sys.path[:0] = [str(SOURCE/"scripts"), str(SOURCE)]
import nico_b2_experiment as experiment
from epoch_recovery import recovery_folder
RECOVERY = recovery_folder(WORK, Path("/kaggle/working"), Path("/kaggle/input"), "OTDiag_E1_resume") if STAGE == "E1" else None
if RECOVERY:
    print("Recovery folder:", RECOVERY)
DESIGN = {design!r}
arms, manifest, cache, prior = experiment.prepare(STAGE, WORK, DESIGN, SOURCE/"b2_manifest.csv", recovery=RECOVERY)
"""),code("experiment.train(WORK, arms, manifest, cache, recovery=RECOVERY)"),
               code("experiment.finish(STAGE, WORK, arms, manifest, prior)")]
        dest=ROOT/"notebooks"/(name+".ipynb")
        dest.write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=metadata,cells=cells),ensure_ascii=False,indent=1)+"\n",encoding="utf8")
        for c in json.loads(dest.read_text(encoding="utf8"))["cells"]:
            if c["cell_type"]=="code": ast.parse("".join(c["source"]))
    print("Locked B2:",design["b2_manifest_sha256"])
    print(*NAMES.values(),sep="\n")

if __name__=="__main__":
    main()

