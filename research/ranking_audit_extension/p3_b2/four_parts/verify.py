"""Local CPU self-test. All simulated outputs live in a temporary directory."""
import os, tempfile, json, ast, zipfile, io, base64, lzma
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
import worker as w
import merge
torch.set_num_threads(2)
D=Path(__file__).resolve().parent
tr,va,te=w.validate()
for part in (1,2,3,4):
    name=f'NICO_P3x4_Part{part}_2xT4.ipynb'
    nb=json.loads((D/name).read_bytes())
    codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    for s in codes:compile(s,name,'exec')
    assert f'PART = {part}' in codes[0]
    blob=base64.b64decode(ast.parse(codes[1]).body[0].value.args[0].value)
    assert w.digest(blob) in codes[1]
    with zipfile.ZipFile(io.BytesIO(lzma.decompress(blob))) as z:
        for f in z.namelist():assert z.read(f)==(D/f).read_bytes()
    assert w.load(D/'release.json')['notebooks'][name]['sha256']==w.sha256_file(D/name)
old=pd.read_csv(D/'original_matrix.csv').drop(columns='part').sort_values('job_id').reset_index(drop=True)
pd.testing.assert_frame_equal(old,w.jobs.drop(columns='part').sort_values('job_id').reset_index(drop=True))
for name in ['assignments.npz','b2_manifest.csv','protocol.json','historical.py']:
    assert w.sha256_file(D/name)==json.loads((D/'original_hashes.json').read_text())[name]
print('Notebook payloads, manifest, Q5, ESS, arms and seeds OK.')
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=torch.nn.Linear(3,6)
    def forward(self,x):return self.fc(x.mean((2,3)))
w.make_resnet50=lambda dev,n:Tiny().to(dev)
dev=torch.device('cpu')
torch.manual_seed(91)
train=torch.utils.data.TensorDataset(torch.randint(0,255,(5400,3,4,4),dtype=torch.uint8),torch.arange(5400)%6,torch.arange(5400))
with tempfile.TemporaryDirectory() as td:
    tmp=Path(td)
    w.W=merge.W=tmp/'work';w.I=merge.I=tmp/'input';w.T=tmp/'cache'
    for folder in [w.W,w.I,w.T]:folder.mkdir()
    w.smoke(dev,train)
    # Run actual loss/backpropagation on a full epoch, both objectives.
    cache={}
    for loss in ('CE','FastDRO'):
        state=w.setup(dev,41001)
        row=w.jobs[w.jobs.loss==loss].iloc[0]
        loader=w.batches(train,w.dist(row),41001,1)
        loader.num_workers=0
        values=[w.step(state,dev,b,loss) for b in loader]
        data=w.capture(values)
        hist=[dict(epoch=0,loss=float(np.mean([v[0] for v in values])),skipped=0)]
        arr=w.pack([data])
        w.check_trace(arr['idx'],arr['v'],arr['loss'],arr['skip'],loss,hist)
        assert np.array_equal(arr['idx'][0],torch.multinomial(torch.as_tensor(w.dist(row)),5400,True,generator=torch.Generator().manual_seed(w.epoch_seed(41001,1)+1)).numpy())
        cache[loss]=(arr,hist)
        if loss=='FastDRO':
            assert np.std(arr['v'][0,:128])>0
            assert (arr['v'][0,:128]@arr['loss'][0,:128])>arr['loss'][0,:128].mean()
    print('Both real losses: CPU forward/backward, coefficients and 24-image final batch passed.')
    real=w.batches
    def batches(ds,p,seed,e):
        g=torch.Generator().manual_seed(w.epoch_seed(seed,e)+1)
        return torch.multinomial(torch.as_tensor(p),5400,True,generator=g).split(128)
    def step(state,dev,b,loss):
        return (1.,0,b.short(),torch.ones(len(b)),torch.ones(len(b))/len(b))
    class Interruption(Exception):pass
    def interrupt(ds,p,seed,e):
        if e==33:raise Interruption()
        return batches(ds,p,seed,e)
    row=next(w.jobs.itertuples())
    folder=w.base(row.part)
    folder.mkdir()
    with patch.object(w,'batches',interrupt),patch.object(w,'step',step),patch.object(w,'predict',lambda *a:va.y.to_numpy()):
        try:w.fit(row,dev,train,None,va)
        except Interruption:pass
        else:raise AssertionError('test did not stop')
    assert len(w.read(folder/row.job_id/'resume.pt')['history'])==30
    w.put(folder/'run_lock.json',dict(bundle=w.sha256_file(D/'bundle.json')))
    folder.rename(w.I/folder.name)
    folder.mkdir()
    w.restore_part(1)
    with patch.object(w,'batches',batches),patch.object(w,'step',step),patch.object(w,'predict',lambda *a:va.y.to_numpy()):
        w.fit(row,dev,train,None,va)
    rec=w.done(folder/row.job_id,row)
    assert rec['resumed_at']==30 and len(rec['files'])==7
    print('Interrupted at 33, restored at 30 from attached output. All 100 epochs replayed exactly.')
    for part in (1,2,3,4):
        rows=w.jobs[w.jobs.part==part]
        lock=dict(part=part,bundle=w.sha256_file(D/'bundle.json'),images=w.cfg['images_sha256'],protocol=w.cfg,jobs=rows.job_id.tolist())
        files={'run_lock.json':json.dumps(lock).encode()}
        rec={};pred=dict(ids=te.img_id.to_numpy())
        for row in rows.itertuples():
            a,h=cache[row.loss]
            stat=w.metrics(va,va.y.to_numpy())
            hist=[dict(epoch=e,skipped=0,loss=h[0]['loss'],pred=va.y.tolist(),**stat) for e in range(100)]
            hist[4]['skipped']=1
            s=io.BytesIO()
            blocks={k:np.repeat(v,100,axis=0) for k,v in a.items()}
            blocks['skip'][4,3]=True
            np.savez_compressed(s,**blocks)
            parts={'trace.npz':s.getvalue(),'history.json':json.dumps(hist).encode()}
            for file,raw in parts.items():files[row.job_id+'/'+file]=raw
            rec[row.job_id]=dict(identity=w.marker(row),epoch=0,resumed_at=0,seconds=1.,files={f:w.digest(raw) for f,raw in parts.items()})
            for tag in ['selected',*w.STAGES]:pred[row.job_id+'_'+tag]=te.y.to_numpy()
        files['checkpoint_lock.json']=json.dumps(rec).encode()
        s=io.BytesIO();np.savez(s,**pred);files['holdout.npz']=s.getvalue()
        files['hashes.json']=json.dumps({k:w.digest(v) for k,v in files.items()}).encode()
        with zipfile.ZipFile(w.I/f'NICO_P3x4_part{part}_results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for n,v in files.items():z.writestr(n,v)
        if part<4:
            try:merge.verify_parts()
            except RuntimeError as exc:assert f'part{part+1}' in str(exc)
            else:raise AssertionError('Premature release')
    print('Testing merge with synthetic inputs only.')
    merge.combine()
    table=pd.read_csv(w.W/'P3x4_joint/per_fit.csv')
    assert len(table)==100 and (table.wga==100).all()
    assert (table.query("stage=='e100'").steps==4299).all()
    assert len(pd.read_csv(w.W/'P3x4_joint/contrasts.csv'))==30
    print('Joint merge, skip exclusion, fixed epochs and selected checkpoint OK.')
