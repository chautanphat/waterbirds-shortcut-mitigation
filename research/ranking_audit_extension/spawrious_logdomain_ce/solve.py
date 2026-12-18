"""Rebuild the probability vectors from frozen features. No training or evaluation."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib,json
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.optimize import brentq
D=Path(__file__).resolve().parent
def solve(x,df):
    s=df[df.split.isin(['train','ot_reference'])].reset_index(drop=True)
    assert x.shape==(2240,2048) and np.isfinite(x).all()
    tr=s[s.split=='train']
    y=tr.y.to_numpy()
    g=tr.group.to_numpy()
    ids=tr.img_id.to_numpy()
    score=np.empty(len(tr))
    logs=[]
    for k in range(4):
        ix=np.flatnonzero(y==k)
        jj=np.flatnonzero((s.split=='ot_reference')&(s.y==k))
        cost=cdist(x[tr.index[ix]],x[jj],metric='sqeuclidean')
        eps=.03*cost.mean()
        kernel=-cost/eps
        n,m=kernel.shape
        assert m==60
        v=np.zeros(m)
        for step in range(1,10001):
            u=-np.log(n)-logsumexp(kernel+v,axis=1)
            v=-np.log(m)-logsumexp(kernel+u[:,None],axis=0)
            if step%10==0:
                mat=np.exp(kernel+u[:,None]+v)
                er=abs(mat.sum(1)-1/n).sum()
                ec=abs(mat.sum(0)-1/m).sum()
                if max(er,ec)<1e-10:break
        assert max(er,ec)<1e-10
        c=eps*(u-np.median(u))
        mad=np.median(abs(c))
        assert mad>0
        score[ix]=c/mad
        logs.append(dict(label=k,train=n,ref=m,epsilon=eps,steps=step,row_L1=er,col_L1=ec,mad=mad))
    E=1/np.sum(.25**2/np.bincount(y))
    def weights(t):
        p=np.empty(len(y))
        for k in range(4):
            h=score[y==k]
            w=np.exp(-(h-h.min())/t)
            w=np.minimum(w/w.mean(),20)
            p[y==k]=w/(4*w.sum())
        return p
    def f(t):
        w=weights(t)
        return 1/(w@w)/E-.43
    grid=np.geomspace(.001,100,501)
    t=max(brentq(f,l,r,xtol=1e-12) for l,r in zip(grid,grid[1:]) if f(l)*f(r)<=0)
    a=weights(t)
    assert a.min()>0 and abs(f(t))<1e-9
    vec=dict(ids=ids,g=g,score=score,A=a,F=a.copy(),temperature=t,ceiling=E)
    for k in range(16):
        i=np.flatnonzero(g==k)
        o=i[np.lexsort((ids[i],a[i]))]
        vec['F'][o]=a[o[::-1]]
    for seed in range(41001,41006):
        rng=np.random.default_rng(seed)
        b=a.copy()
        for k in range(16):
            i=np.flatnonzero(g==k)
            b[i]=rng.permutation(a[i])
        vec['B'+str(seed)]=b
    return vec,pd.DataFrame(logs)
if __name__=='__main__':
    raw=D.parents[2]/'revision_ot_diagnostics/evidence/spawrious_cpu/manifest.csv'
    df=pd.read_csv(raw)
    df['img_id']=np.arange(len(df))
    vec,logs=solve(np.load(D/'features.npy'),df)
    np.savez(D/'spaw.npz',**vec)
    logs.to_csv(D/'solver.csv',index=False)
    print(logs.to_string(index=False))
    print('temperature',vec['temperature'],'ESS',1/(vec['A']@vec['A']),np.bincount(df[df.split=='train'].y))
