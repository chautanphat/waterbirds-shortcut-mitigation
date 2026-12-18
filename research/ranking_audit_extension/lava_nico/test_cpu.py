import os,sys,json,shutil,tempfile,hashlib,zipfile,time
from pathlib import Path
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'payload'))
import worker as w
import numpy as np,pandas as pd,torch
torch.set_num_threads(1)
torch.cuda.is_available=lambda:False
tr,va,te=w.validate()
print('REAL weights+split:',len(tr),len(va),len(te),'OK')
print(w.jobs.groupby(['lane','arm']).size())
for row in w.jobs.itertuples():
    if row.arm=='B':
        rng=np.random.default_rng([92001,row.seed])
        for k in range(36):
            ix=np.where(w.vec['g']==k)[0]
            np.testing.assert_array_equal(rng.permutation(w.vec['A'][ix]),w.dist(row)[ix])
from score import calibrated
p,T=calibrated(w.vec['lava_value'],tr.y.to_numpy());np.testing.assert_allclose(p,w.vec['A'])
print('ALL B replays + temperature calibration OK',T)
# Tiny CPU model, real worker checkpoint writes, epoch RNG, sample trace, validation selection.
row=next(w.jobs.itertuples())
dev=torch.device('cpu')
w.make_model=lambda dev,block:torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(3,6))
original_loader=w.DataLoader
def loader(*a,**kw):
    kw['num_workers']=0
    return original_loader(*a,**kw)
w.DataLoader=loader
torch.manual_seed(1)
def ds(df):
    return torch.utils.data.TensorDataset(torch.randint(0,255,(len(df),3,1,1),dtype=torch.uint8),
           torch.tensor(df.y.to_numpy()),torch.arange(len(df)))
train=ds(tr);val=w.eval_loader(ds(va))
with tempfile.TemporaryDirectory(dir=D) as temp:
    tmp=Path(temp)
    w.I=tmp/'inputs';w.W=w.I/'old';root=w.base(1)
    root.mkdir(parents=True)
    w.put(root/'run_lock.json',dict(bundle=w.sha256_file(w.D/'bundle.json')))
    # deterministic pause after 11 epochs and a corrupted most recent file
    orig=w.predict
    def stop_after(*a):
        stop_after.n+=1
        if stop_after.n==11:(w.W/'NICO_LAVA_STOP').touch()
        return orig(*a)
    stop_after.n=0;w.predict=stop_after
    w.fit(row,dev,train,val,va)
    prev=root/row.job_id
    assert w.partial(prev/'resume.pt',row)[0]==11
    assert w.partial(prev/'previous.pt',row)[0]==10
    w.W=tmp/'normal';w.restore_part(1)
    assert w.partial(w.base(1)/row.job_id/'resume.pt',row)[0]==11
    (prev/'resume.pt').write_bytes(b'corrupt')
    w.W=tmp/'fallback';w.restore_part(1)
    assert w.partial(w.base(1)/row.job_id/'resume.pt',row)[0]==10
    w.predict=orig
    w.fit(row,dev,train,val,va)
    resumed=w.base(1)/row.job_id
    assert w.done(resumed,row)['resumed_at']==10
    w.W=tmp/'clean';w.base(1).mkdir(parents=True)
    w.fit(row,dev,train,val,va)
    clean=w.base(1)/row.job_id
    for tag in ['best.pt','e100.pt']:
        for key,x in w.read(clean/tag)['model'].items():
            assert torch.equal(w.read(resumed/tag)['model'][key],x)
    assert w.load(resumed/'history.json')==w.load(clean/'history.json')
    print('100-epoch tiny CPU vs interrupted/resumed fit: IDENTICAL')
    w.I=tmp/'fallback';w.W=tmp/'restored'
    w.put(w.I/'NICO_LAVA_runs'/'run_lock.json',dict(bundle=w.sha256_file(w.D/'bundle.json')))
    w.restore_part(1)
    assert w.done(w.base(1)/row.job_id,row)['resumed_at']==10
    w.fit(row,dev,train,val,va)
    print('Complete restore + skip OK')
    # Synthetic fixture for complete export, never saved as research data.
    w.put(w.base(1)/'run_lock.json',dict(bundle=w.sha256_file(w.D/'bundle.json')))
    for r in list(w.jobs.itertuples())[1:]:
        folder=w.base(1)/r.job_id
        shutil.copytree(clean,folder)
        rec=w.load(folder/'complete.json');rec['identity']=w.marker(r)
        w.put(folder/'complete.json',rec)
    w.dataset=lambda frame:ds(frame)
    w.predict=lambda model,unused,loader: orig(model,dev,loader)
    w.seal(1)
    with zipfile.ZipFile(w.W/'NICO_LAVA_results.zip') as z:
        assert not z.testzip()
        m=pd.read_csv(z.open('tables/summary.csv'))
        assert len(m)==84 and len(pd.read_csv(z.open('tables/paired.csv')))==60
        assert len(pd.read_csv(z.open('tables/training_audit.csv')))==15
        assert m.query("effect in ['R','G','D']")['mean'].abs().max()==0
        print('Export smoke OK')
