"""Rebuild B2 frozen features once on CPU using archived preprocessing."""
from pathlib import Path
import zipfile, json, hashlib, io, os, sys
import numpy as np, pandas as pd, torch, torchvision
from PIL import Image
from historical import normalize_u8_batch, _decode_rgb_256_bytes
D=Path(__file__).resolve().parent
root=D.parents[2]
sha=lambda x:hashlib.sha256(x).hexdigest()
torch.set_num_threads(8)
weights=Path(torch.hub.get_dir())/'checkpoints/resnet50-0676ba61.pth'
assert sha(weights.read_bytes())==json.loads((D.parent/'P1_protocol.json').read_text())['train']['pretrained_sha256']
model=torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
model.fc=torch.nn.Identity()
model.eval()
df=pd.read_csv(D/'b2_manifest.csv')
a=df[df.split_name=='train']
b=df[(df.split_name=='val_ref')&(df.role=='C')]
assert (len(a),len(b))==(5400,300)
order=pd.concat([a,b])
assert set(order.split_name)=={'train','val_ref'}
mean=torch.tensor([.485,.456,.406]).reshape(1,3,1,1)
std=torch.tensor([.229,.224,.225]).reshape(1,3,1,1)
path=D/'features.npy'
X=np.lib.format.open_memmap(path,dtype=np.float32,mode='w+',shape=(5700,2048))
with torch.inference_mode(),zipfile.ZipFile(root.parent/'track_1.zip') as z:
    lookup={'/'.join(n.split('/')[-3:]):n for n in z.namelist()}
    for i in range(0,len(order),32):
        batch=[_decode_rgb_256_bytes(z.read(lookup[p]))[16:240,16:240,:] for p in order.img_path.iloc[i:i+32]]
        inp=torch.from_numpy(np.stack(batch)).permute(0,3,1,2).contiguous()
        X[i:i+len(batch)]=model(normalize_u8_batch(inp,mean,std)).numpy()
        if i%320==0:print(i,len(order),flush=True)
X.flush()
assert np.isfinite(X).all()
ids=order.img_id.to_numpy('<i8')
record=dict(device='cpu',dtype=str(X.dtype),shape=list(X.shape),feature_file_sha256=sha(path.read_bytes()),
            ordered_ids_sha256=sha(ids.tobytes()),torch=torch.__version__,torchvision=torchvision.__version__,
            weights=sha(weights.read_bytes()),batch=32,threads=torch.get_num_threads(),numpy=np.__version__,
            method='Re-extracted, frozen V1 penultimate. B2 RGB256 center224, CPU FP32, no test/selection, train then val_ref role C.',
            historical_py=sha((D/'historical.py').read_bytes()),extract_py=sha(Path(__file__).read_bytes()))
(D/'features_manifest.json').write_text(json.dumps(record,indent=2))
print(record)
