"""Audit and bootstrap NICO_LAVA_results.zip. Run with Python, numpy and pandas."""
from pathlib import Path
import zipfile, io, json, hashlib
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
tables=out/'NICO_LAVA_tables'
tables.mkdir(exist_ok=True)
def read(x,key):return json.loads(x.read(key))
def npz(x,key):return np.load(io.BytesIO(x.read(key)),allow_pickle=False)

arc=zipfile.ZipFile(out/'NICO_LAVA_results.zip')
assert all(hashlib.sha256(arc.read(k)).hexdigest()==h for k,h in read(arc,'hashes.json').items())
act=pd.read_csv(io.BytesIO(arc.read('protocol/active.csv')))
val=act.query("split_name=='val_select'")
te=act.query("split_name=='test' and omit_in_unique_sensitivity==0")
p=npz(arc,'holdout.npz')
vec=np.load(io.BytesIO(arc.read('protocol/nico.npz')))
jobs=pd.read_csv(io.BytesIO(arc.read('protocol/matrix.csv')))
v=vec['A'];g=vec['g']
skips=[]
for j in jobs.itertuples():
 w=vec[j.arm if j.arm!='B' else 'B'+str(j.seed)]
 assert hashlib.sha256(w.tobytes()).hexdigest()==j.vector
 assert abs(1/(w@w)-1238.4)<1e-7 and abs(w.sum()-1)<1e-10
 for i in range(36):
  np.testing.assert_array_equal(np.sort(w[g==i]),np.sort(v[g==i]))
  if j.arm=='F':
   a=v[g==i]; b=w[g==i]
   assert np.isclose(a@b,np.sort(a)@np.sort(a)[::-1],atol=1e-15,rtol=1e-10)
 hist=read(arc,j.job_id+'/history.json')
 tr=npz(arc,j.job_id+'/trace.npz')
 assert tr['idx'].shape==(100,5400) and np.isfinite(tr['loss']).all()
 assert tr['skip'].sum(1).tolist()==[h['skipped'] for h in hist]
 skips+= [(j.job_id,int(i)+1,int(t)+1) for i,t in np.argwhere(tr['skip'])]
 ok=np.array([h['pred'] for h in hist])==val.y.to_numpy()
 vacc=np.stack([ok[:,val.group_id==i].mean(1) for i in range(36)],axis=1)*100
 np.testing.assert_allclose(vacc,[h['groups'] for h in hist])
 np.testing.assert_allclose(vacc.min(1),[h['wga'] for h in hist])
 np.testing.assert_allclose(ok.mean(1)*100,[h['avg'] for h in hist])
print('Checks passed. Skips',skips)
assert len(te)==1788
np.testing.assert_array_equal(p['ids'][np.isin(p['ids'],te.img_id)],te.img_id)
def bootstrap(joint):
    rng=np.random.Generator(np.random.PCG64(6162026 if joint else 12345))
    if joint:
        blocks=rng.integers(0,5,(10000,5))
    ok=np.stack([p[j+'_'+s][np.isin(p['ids'],te.img_id)]==te.y.to_numpy() for s in ['selected','e100'] for j in jobs.job_id]).astype(float)
    assert list(jobs.job_id)==[a+'_'+str(i) for i in range(41001,41006) for a in 'ABF']
    mins=np.full((10000,len(ok)),101.)
    for i in range(36):
     mat=ok[:,te.group_id==i]
     n=mat.shape[1]
     draw=rng.integers(0,n,(10000,n))
     counts=np.bincount((draw+np.arange(10000)[:,None]*n).ravel(),minlength=10000*n).reshape(-1,n)
     mins=np.minimum(mins,(counts@mat.T)*100/n)
    m=mins.reshape(-1,2,5,3)
    sampled=np.take_along_axis(m,blocks[:,None,:,None],axis=2) if joint else m
    a,b,f=sampled.mean(axis=2).transpose(2,1,0)
    rows=[]
    for name,arr in {'R':b-f,'G':a-b,'D':2*b-a-f,'A_minus_F':a-f}.items():
     for stage,x in zip(['selected','e100'],arr):
      l,h=np.percentile(x,[2.5,97.5])
      rows.append(dict(stage=stage,effect=name,lo95=l,hi95=h))
    print(pd.DataFrame(rows))
    pd.DataFrame(rows).to_csv(tables/('joint_bootstrap_unique.csv' if joint else 'test_bootstrap_unique.csv'),index=False)
    
bootstrap(False)
bootstrap(True)

