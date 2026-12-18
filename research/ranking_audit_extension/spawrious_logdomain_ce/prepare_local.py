from pathlib import Path
import sys, os, json, zipfile, hashlib
D=Path(__file__).resolve().parent
R=D.parents[2]
sys.path.insert(0,str(R/'revision_ot_diagnostics'))
import run_spawrious_cpu as cpu
from spawrious_inventory import EVIDENCE, IMAGES
cpu.torch.set_num_threads(min(8,os.cpu_count()))
df=cpu.pd.read_csv(EVIDENCE/'manifest.csv')
ck=Path(cpu.torch.hub.get_dir())/'checkpoints/resnet50-0676ba61.pth'
print('checkpoint',cpu.digest(ck),flush=True)
assert cpu.digest(EVIDENCE/'manifest.csv')==json.loads((EVIDENCE/'inventory_receipt.json').read_text())['manifest_sha256']
with zipfile.ZipFile(R/'notebooks'/'Spawrious_CE_inputs.zip','w') as z:
    z.write(ck,ck.name)
    for r in df.itertuples():
        path=IMAGES/r.image_path
        assert cpu.digest(path)==r.sha256
        z.write(path,r.image_path)
print('packaged 4800',flush=True)
subset=df[df.split.isin(['train','ot_reference'])].reset_index(drop=True)
arr=cpu.extract_features(subset,ck)
cpu.np.save(D/'features.npy',arr)
print(arr.shape)
