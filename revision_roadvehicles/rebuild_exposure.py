"""Reconstruct frozen sampling probabilities and unique source exposure from the local archive."""
from pathlib import Path
import sys, json, io, zipfile, hashlib
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from audit_paper_manifests_and_logs import build_hard_df, ImgDS, ot_reweight
DATA = ROOT / 'data/roadvehicles/data/final_dataset'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
meta = pd.read_csv(DATA / 'metadata.csv')
sources = pd.read_parquet(DATA / 'composite_manifest.parquet').set_index('img_id')
train = meta.query('split==0')
ref = pd.read_csv(DATA / 'reference_manifest.csv').sort_values('img_id')
archive = ROOT / 'data/RoadVehicles_4x8_POTER_final.zip'
model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
model = torch.nn.Sequential(*list(model.children())[:-1]).to(device).eval()
transform = ImgDS([]).tf
def features(frame, z):
    batches = []
    names = frame.img_filename.tolist()
    with torch.inference_mode():
        for i in range(0,len(names),64):
            images = [transform(Image.open(io.BytesIO(z.read('data/final_dataset/'+n))).convert('RGB')) for n in names[i:i+64]]
            batches.append(model(torch.stack(images).to(device)).flatten(1).cpu().numpy())
    return np.concatenate(batches)
with zipfile.ZipFile(archive) as z:
    X = features(train,z)
    Xref = features(ref,z)
hard, hard_hash = build_hard_df(meta)
rows, vectors = [], []
def unique(prob, draws):
    return -np.expm1(draws*np.log1p(-np.asarray(prob,dtype=float))).sum()
for regime,df in [('Hard',hard.query('split==0')),('Moderate',train)]:
    idx=pd.Index(train.img_id).get_indexer(df.img_id)
    y=df.y.to_numpy(); f=ot_reweight.compute_ot_potentials(X[idx],y,Xref,ref.y.to_numpy(),reg_scale=.03,device=device)
    policies={'Default':ot_reweight.compute_sample_weights(f,y,.10,20),'Fixed':ot_reweight.compute_sample_weights(f,y,.30,20),'PerClass':ot_reweight.compute_auto_ess_weights(f,y,.43,20)[0],'Global':ot_reweight.compute_global_auto_ess_weights(f,y,.43,20)[0]}
    for name,w in policies.items():
        p=w/w.sum(); t=sources.loc[df.img_id].copy();t['p']=p;N=len(t)
        vectors.append(pd.DataFrame({'regime':regime,'policy':name,'img_id':t.index,'p':p}))
        for gid,g in t.groupby('group_id'):
            row=dict(regime=regime,policy=name,group=int(gid),n=len(g),mass=g.p.sum(),ratio=g.p.sum()*N/len(g),unique=unique(g.p,N),ess=g.p.sum()**2/g.p.pow(2).sum())
            for col,key in [('foreground_source_image_id','fg'),('foreground_instance_id','instance'),('background_source_id','bg')]:
                agg=g.groupby(col).p.sum()
                row[key+'_available']=len(agg);row[key+'_unique']=unique(agg,N)
            rows.append(row)
        print(regime,name,'U',round(unique(p,N),1),flush=True)
pd.concat(vectors).to_csv(OUT/'sampling_probabilities.csv.gz',index=False)
pd.DataFrame(rows).to_csv(OUT/'source_exposure.csv',index=False)
print('complete',device,torch.__version__,hard_hash)
