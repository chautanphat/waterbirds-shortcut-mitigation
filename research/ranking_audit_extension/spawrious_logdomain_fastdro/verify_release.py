from pathlib import Path
import io, sys, json, hashlib, tempfile, zipfile, base64,lzma
import numpy as np, pandas as pd, torch
from scipy.stats import t
import worker as w
from analyze import analyze
D=Path(__file__).resolve().parent
C=D.parent/'spawrious_logdomain_ce'
N=D.parents[2]/'notebooks'
nb=json.loads((N/'Spawrious_Log64_FastDRO_2xT4.ipynb').read_text(encoding='utf8'))
for cell in nb['cells']:
    if cell['cell_type']=='code':compile(''.join(cell['source']),'nb','exec')
w.validate()
assert (C/'spaw.npz').read_bytes()==(D/'spaw.npz').read_bytes()
def rngsrc(path):
    code=(path/'worker.py').read_text()
    return code[code.index('def epoch_seed'):code.index('def eval_loader')]
assert rngsrc(C)==rngsrc(D)
display=FileLink=lambda x:None
exec(''.join(nb['cells'][-1]['source']).split('ce_path=find_result')[0].replace('from IPython.display import display, FileLink',''))
with tempfile.TemporaryDirectory(dir=N.parent/'tmp') as tmp:
    src=Path(tmp)
    exec(''.join(nb['cells'][3]['source']))
    for f in src.iterdir():assert f.read_bytes()==(D/f.name).read_bytes()
    assert sha((C/'bundle.json').read_bytes())==w.plan['paired_ce_bundle']
    df=pd.read_csv(src/'manifest.csv')
    locked={};hold={}
    rng=np.random.default_rng(33)
    for r in jobs.itertuples():
        (src/r.job_id).mkdir()
        locked[r.job_id]=dict(epoch=9)
        p=torch.as_tensor(w.dist(r),dtype=torch.double)
        ids=np.stack([torch.multinomial(p,2000,True,generator=torch.Generator().manual_seed(w.epoch_seed(r.seed,e)+1)).numpy().astype('int16') for e in range(100)])
        assert np.array_equal(ids[0],list(w.batches(range(2000),w.dist(r),r.seed,0).sampler))
        v=np.broadcast_to(np.array([1/128]*1920+[1/80]*80,np.float32),ids.shape)
        np.savez(src/r.job_id/'trace.npz',idx=ids,skip=np.zeros((100,16),bool),v=v,loss=np.ones_like(v))
        for name,k in [('test','test'),('audit','validation_audit')]:
            tab=df[df.split==k]
            hold[name+'_ids']=tab.index.to_numpy()
            for stage in ['selected','e100']:
                hold[name+'_'+r.job_id+'_'+stage]=rng.integers(0,4,len(tab))
    np.savez(src/'holdout.npz',**hold)
    (src/'checkpoint_lock.json').write_text(json.dumps(locked))
    analyze(src,src,src)
    assert len(pd.read_csv(src/'robust.csv'))==15
    for d,tag in [(D,'SpawFastDRO'),(C,'SpawCE')]:
        with zipfile.ZipFile(src/(tag+'_results.zip'),'w') as z:
            for f in ['bundle.json','protocol.json','spaw.npz','manifest.csv','matrix.csv']:
                z.write(d/f,'protocol/'+f)
            for f in ['draws.csv','paired.csv']:z.write(src/f,'tables/'+f)
            for j in jobs.job_id:z.write(src/j/'trace.npz',j+'/trace.npz')
            z.writestr('run_lock.json',json.dumps(dict(bundle=sha((d/'bundle.json').read_bytes()))))
    result=compare(src/'SpawCE_results.zip',src/'SpawFastDRO_results.zip',src)
    with zipfile.ZipFile(result) as z:
        assert z.testzip() is None
        table=pd.read_csv(z.open('intervals.csv'))
        assert len(table)==12 and (table.mean_delta_pp==0).all()
torch.manual_seed(1)
for b in (128,80,16):
    losses=torch.rand(b,requires_grad=True)
    obj,_,ess=w.chi2_fast_dro_loss(losses,.5)
    obj.backward()
    grad=losses.grad
    w.check_v(grad.numpy()[None,:],'FastDRO')
    assert obj>losses.mean() and torch.isclose(obj,grad@losses) and abs(ess-.5)<1e-5
print('Release validated including loss, deterministic replay, simulated analysis and paired ZIP.')

