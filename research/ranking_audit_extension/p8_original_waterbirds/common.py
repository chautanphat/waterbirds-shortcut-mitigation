from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
cfg=json.loads((D/'protocol.json').read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
def sha256_file(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        return h.hexdigest()
def check(ok,msg):
    if not ok:raise ValueError(msg)
def splits():
    check(sha256_file(D/'metadata.csv')==cfg['metadata_sha256'],'metadata')
    df=pd.read_csv(D/'metadata.csv')
    df['g']=df.y*2+df.place
    check(len(df)==df.img_id.nunique()==df.img_filename.nunique()==11788 and df.img_id.is_monotonic_increasing,'IDs')
    tr,va,te=[df[df.split==k].reset_index(drop=True) for k in range(3)]
    for rows,c in zip((tr,va,te),([3498,184,56,1057],[467,466,133,133],[2255,2255,642,642])):
        check(np.bincount(rows.g).tolist()==c,'official splits')
    rng=np.random.RandomState(0)
    ref=va.iloc[np.concatenate([rng.choice(np.flatnonzero(va.g==g),n,replace=False) for g,n in enumerate((0,466,133,0))])].reset_index(drop=True)
    check(set(ref.img_id)==set(va.loc[va.y!=va.place,'img_id']),'reference')
    return tr,va,te,ref
def verify(root):
    df=pd.read_csv(D/'metadata.csv')
    hashes=[sha256_file(root/n) for n in df.img_filename]
    check(sha('\n'.join(hashes).encode())==cfg['images_sha256'],'Wrong Waterbirds images. Attach the original Stanford archive.')
def assignments(a,tr):
    v={'A':a,'F':a.copy()}
    g=tr.g.to_numpy()
    ids=tr.img_id.to_numpy()
    check(a.shape==(4795,) and np.isfinite(a).all() and a.min()>=0 and a.sum()>0,'A')
    for k in range(4):
        i=np.flatnonzero(g==k)
        j=i[np.lexsort((ids[i],a[i]))]
        v['F'][j]=a[j[::-1]]
    for seed in cfg['seeds']:
        rng=np.random.default_rng(seed)
        w=a.copy()
        for k in range(4):
            i=np.flatnonzero(g==k)
            w[i]=rng.permutation(a[i])
        v['B'+str(seed)]=w
    for w in v.values():
        for k in range(4):check(np.array_equal(np.sort(a[g==k]),np.sort(w[g==k])),'group multiset')
    return v
