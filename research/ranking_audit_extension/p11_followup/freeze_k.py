"""Freeze the K vector and verify that the archived features and split IDs match."""
from pathlib import Path
import sys,io,zipfile,pickletools,hashlib,json
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
D0=Path(__file__).resolve().parent
p8=D0.parent/'p8_original_waterbirds'
sys.path.insert(0,str(p8))
from common import splits,sha,assignments
tr,va,te,ref=splits()
diag=json.loads((p8/'diagnostics.json').read_bytes())
out=D0.parents[2]/'P11'/'audit'
def make_k(x,z,train,reference,a,group):
    d=np.empty(len(train),dtype=np.float64)
    for y in sorted(train.y.unique()):
        i=train.y.to_numpy()==y
        b=cdist(x[i],z[reference.y.to_numpy()==y],metric='sqeuclidean')
        d[i]=np.sort(b,axis=1)[:,:5].mean(1)
    assert np.isfinite(d).all()
    k=a.copy()
    for g in np.unique(group):
        i=np.flatnonzero(group==g)
        order=i[np.lexsort((train.img_id.to_numpy()[i],d[i]))]
        k[order]=np.sort(a[i])[::-1]
        assert np.array_equal(np.sort(k[i]),np.sort(a[i]))
    return d,k
def check(a,k,g):
    p=a.astype(float)/a.astype(float).sum()
    q=k.astype(float)/k.astype(float).sum()
    assert np.allclose(np.bincount(g,weights=p),np.bincount(g,weights=q),atol=1e-12,rtol=0)
    return dict(ess=1/(p@p),coverage=float((-np.expm1(len(p)*np.log1p(-p))).sum()),tv_A_K=abs(p-q).sum()/2,
                changed=int((k!=a).sum()),K_sha256=sha(k.tobytes()),group_mass=np.bincount(g,weights=q).tolist())
def wb(source):
    with zipfile.ZipFile(source) as p:
        # Read byte strings only. Never execute pickle payloads.
        v=[v.encode('latin1') for op,v,_ in pickletools.genops(p.read(next(s for s in p.namelist() if s.endswith('/data.pkl')))) if op.name=='BINUNICODE' and len(v)>1000]
    x,z=[np.frombuffer(f,dtype='<f4').reshape(-1,2048) for f in [v[0],v[2]]]
    assert sha(v[0]+v[2])==diag['features_sha256']
    assert np.array_equal(np.frombuffer(v[1],dtype='<i8'),tr.y) and np.array_equal(np.frombuffer(v[3],dtype='<i8'),ref.y)
    f=np.load(p8/'frozen.npz')
    a=f['A'];assert sha(a.tobytes())==diag['poter_A_sha256']
    assert np.array_equal(f['ids'],tr.img_id) and np.array_equal(f['ref'],ref.img_id)
    for name,w in assignments(a,tr).items():assert np.array_equal(w,f[name])
    d,k=make_k(x,z,tr,ref,a,tr.g.to_numpy())
    result=check(a,k,tr.g.to_numpy())
    assert abs(result['ess']-diag['ess'])<1e-8
    result.update(features=diag['features_sha256'],A_sha256=diag['poter_A_sha256'],reference=len(ref),seed_ids=list(range(81001,81006)))
    np.savez_compressed(D0/'matched.npz',K=k,ids=f['ids'],reference=f['ref'],d=d)
    (out/'Waterbirds_K.json').write_text(json.dumps(result,indent=2))
    print('WB',result)
def nico():
    root=D0.parent
    p=root/'p1_clean';r=root/'p4abc'
    df=pd.read_csv(p/'b2_manifest.csv')
    assert (p/'b2_manifest.csv').read_bytes()==(r/'nico.csv').read_bytes()
    tr=df.query("split_name=='train'");ref=df.query("split_name=='val_ref' and role=='C'")
    features=np.load(p/'features.npy')
    info=json.loads((p/'features_manifest.json').read_bytes())
    assert sha((p/'features.npy').read_bytes())==info['feature_file_sha256']
    assert sha(pd.concat([tr,ref]).img_id.to_numpy('<i8').tobytes())==info['ordered_ids_sha256']
    old=np.load(p/'assignments.npz');new=np.load(r/'nico.npz')
    g=tr.group_id.to_numpy()
    assert np.array_equal(old['ids'],new['ids']) and np.array_equal(new['ids'],tr.img_id)
    a=new['A'];d,k=make_k(features[:5400],features[5400:],tr,ref,a,g)
    np.testing.assert_allclose(-d,old['priority'],rtol=1e-10)
    for s in range(41001,41006):
        rng=np.random.default_rng(s); b=a.copy()
        for i in range(36):b[g==i]=rng.permutation(a[g==i])
        assert np.array_equal(b,new['B'+str(s)])
    result=check(a,k,g)
    result.update(old_vs_P4A_tv=float(abs(a-old['p']).sum()/2),same_multisets=bool(np.array_equal(np.sort(old['p']),np.sort(a))),B_matches=[np.array_equal(old['B'+str(i)],new['B'+str(i)]) for i in range(41001,41006)])
    print('NICO',str(result)[-240:])
    (out/'NICO_compatibility.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(D0/'nico_k.npz',K=k,d=d,ids=new['ids'],g=g,A=a)
if __name__=='__main__':
    wb(sys.argv[1]);nico()
