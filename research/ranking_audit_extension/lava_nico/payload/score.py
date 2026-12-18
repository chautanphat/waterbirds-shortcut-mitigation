"""Rebuild NICO++ LAVA scores from the locked P1 features. No test/selection features."""
from pathlib import Path
import json,hashlib,time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment,brentq
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from scipy.special import softmax
sha=lambda b:hashlib.sha256(b).hexdigest()
D=Path(__file__).resolve().parent

def lava(X,y,yr):
    # Eq. 1, c=1. The empirical conditional W1 is exactly a square assignment
    # because all class sizes are multiples of 50 and refs have uniform mass.
    n=len(y); m=len(yr)
    cost=cdist(X[:n], X[n:],metric="euclidean")
    scale=cost.mean()
    cost/=scale
    W=np.zeros((6,6))
    for i in range(6):
        for j in range(6):
            block=cost[np.ix_(y==i,yr==j)]
            a,b=block.shape
            assert b==50 and a%b==0
            rows,cols=linear_sum_assignment(np.repeat(block,a//b,axis=1))
            W[i,j]=block[rows,cols//(a//b)].mean()
        print("Label W1",i,W[i],flush=True)
    cost+=W[y[:,None],yr[None,:]]
    eps=0.1
    K=np.exp(-cost/eps)
    v=np.ones(m)
    for t in range(1,5001):
        u=(1/n)/(K@v)
        v=(1/m)/(K.T@u)
        if t%10==0:
            err=max(abs(u*(K@v)-1/n).sum(),abs(v*(K.T@u)-1/m).sum())
            if err<1e-10:break
    assert err<1e-10 and np.isfinite(u).all() and min(u)>0
    f=eps*np.log(u)
    value=-(n*f-f.sum())/(n-1) # minus calibrated source gradient, Eq. 3
    return value,W,dict(mean_euclidean=float(scale),epsilon=eps,marginal_L1=float(err),iterations=t)

def calibrated(score,y):
    cls=[np.where(y==i)[0] for i in range(6)]
    z=score.copy()
    for ix in cls:
        d=score[ix]-np.median(score[ix])
        z[ix]=d/np.median(np.abs(d))
    def weights(temp):
        p=np.zeros_like(z)
        for ix in cls:
            w=np.minimum(len(ix)*softmax(z[ix]/temp),20)
            p[ix]=w/(6*w.sum())
        return p
    target=.43*36/sum(1/len(ix) for ix in cls)
    T=brentq(lambda temp:1/np.square(weights(temp)).sum()-target,.01,1e3,xtol=1e-13)
    return weights(T),T

def make(src,prev,output):
    start=time.monotonic()
    info=json.loads((src/'features_manifest.json').read_text())
    raw=src/'features.npy'
    assert sha(raw.read_bytes())==info['feature_file_sha256']
    df=pd.read_csv(prev/'nico.csv')
    tr=df.query("split_name=='train'")
    ref=df.query("split_name=='val_ref' and role=='C'")
    order=pd.concat([tr,ref]).img_id.to_numpy('<i8')
    assert sha(order.tobytes())==info['ordered_ids_sha256']
    X=np.load(raw,allow_pickle=False)
    assert X.shape==(5700,2048) and np.isfinite(X).all()
    y=tr.y.to_numpy()
    scores,W,stats=lava(X,y,ref.y.to_numpy())
    p,T=calibrated(scores,y)
    ids=tr.img_id.to_numpy();g=tr.group_id.to_numpy()
    with np.load(prev/'nico.npz',allow_pickle=False) as r:
        np.testing.assert_array_equal(ids,r['ids'])
        np.testing.assert_array_equal(g,r['g'])
        original=r['A']
    data=dict(ids=ids,g=g,A=p,F=p.copy(),lava_value=scores,label_W1=W,reference_ids=ref.img_id.to_numpy())
    ranks=[]
    for k in range(36):
        ix=np.flatnonzero(g==k)
        a=ix[np.lexsort((ids[ix],p[ix]))]
        data['F'][a]=p[a[::-1]]
        ranks.append(dict(group=k,n=len(ix),spearman_final_probs=float(spearmanr(original[ix],p[ix]).statistic),
                         mass=p[ix].sum(),potermass=original[ix].sum(),
                         coverage=(-np.expm1(len(p)*np.log1p(-p[ix]))).sum(),ess=p[ix].sum()**2/(p[ix]@p[ix])))
    for seed in range(41001,41006):
        b=p.copy()
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([92001,seed])))
        for k in range(36):
            ix=np.flatnonzero(g==k);b[ix]=rng.permutation(p[ix])
        data['B'+str(seed)]=b
    np.savez_compressed(output/'nico.npz',**data)
    pd.DataFrame(ranks).to_csv(output/'group_diagnostics.csv',index=False)
    stats.update(features=info,temperature=T,ess=1/(p@p),group_mean_spearman=float(pd.DataFrame(ranks).spearman_final_probs.mean()),
                 tv_poter=float(abs(p-original).sum()/2),tv_AF=float(abs(p-data['F']).sum()/2))
    (output/'score_info.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    print({k:v for k,v in stats.items() if k!='features'},time.monotonic()-start)
if __name__=='__main__':
    make(D.parent/'p1_clean',D.parent/'p5a',D)
