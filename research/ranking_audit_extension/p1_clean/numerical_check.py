"""Post hoc numerical sensitivity. Run after extract.py. No training."""
from pathlib import Path
import numpy as np, pandas as pd, torch, hashlib,json,io,zipfile
from scipy.special import logsumexp
from scipy.stats import spearmanr
from scipy.optimize import brentq
D=Path(__file__).resolve().parent
torch.set_num_threads(4)
mf=pd.read_csv(D/'b2_manifest.csv')
tr=mf.query("split_name=='train'");ref=mf.query("split_name=='val_ref' and role=='C'")
assert hashlib.sha256((D/'features.npy').read_bytes()).hexdigest()==json.loads((D/'features_manifest.json').read_text())['feature_file_sha256']
x=np.load(D/'features.npy',mmap_mode='r')
with zipfile.ZipFile(D.parents[2]/'revision_ot_diagnostics/incoming_zips/NICO_B2_P1_CE_results.zip') as z:
    old=np.load(io.BytesIO(z.read('bundle/b2_ot_scores.npz')))['f_star']
    p=np.load(io.BytesIO(z.read('bundle/assignments.npz')))['p']
scores=np.empty((2,len(tr)))
stats=[]
y=tr.y.to_numpy()
for k in range(6):
    idx=np.flatnonzero(y==k)
    jj=5400+np.flatnonzero(ref.y.to_numpy()==k)
    C=torch.cdist(torch.tensor(x[idx]),torch.tensor(x[jj])).pow(2)
    reg=float(C.mean().item()*.03)
    K=torch.exp(-C/reg)
    n,m=K.shape
    a,b=torch.full((n,),1/n),torch.full((m,),1/m)
    u,v=torch.ones(n),torch.ones(m)
    for it in range(300):
        prev=u
        u=a/(K.mv(v)+1e-12)
        v=b/(K.T.mv(u)+1e-12)
        if it%20==0 and (u-prev).abs().max()<1e-6:break
    plan=u[:,None]*K*v[None,:]
    lk=-C.numpy().astype(float)/reg
    lv=np.zeros(m)
    for step in range(1,10001):
        lu=-np.log(n)-logsumexp(lk+lv[None,:],axis=1)
        lv=-np.log(m)-logsumexp(lk+lu[:,None],axis=0)
        if step%10==0:
            mat=np.exp(lk+lu[:,None]+lv[None,:])
            er=max(abs(mat.sum(1)-1/n).sum(),abs(mat.sum(0)-1/m).sum())
            if er<1e-10:break
    assert er<1e-10
    for j,raw in enumerate([(reg*torch.log(u)).numpy().astype(float),reg*lu]):
        med=np.median(raw)
        scores[j,idx]=(raw-med)/np.median(abs(raw-med))
    stats.append(dict(y=k,steps=it+1,row_L1=(plan.sum(1)-a).abs().sum().item(),
        col_L1=(plan.sum(0)-b).abs().sum().item(),rho=spearmanr(old[idx],scores[0,idx]).statistic,
        log_steps=step,log_error=er))
def match(s):
    def weights(T):
        w=np.empty(len(y))
        for k in range(6):
            sub=s[y==k]
            v=np.exp(-(sub-sub.min())/(T+1e-12))
            v=np.minimum(v/(v.mean()+1e-12),20)
            w[y==k]=v/(v.mean()+1e-12)*(len(y)/(6*len(v)))
        return w/w.sum()
    T=brentq(lambda T:1/(weights(T)@weights(T))-1238.4,.001,100,xtol=1e-6)
    return weights(T)
assert abs(match(old)-p).max()<1e-9
r,l=map(match,scores)
group=[]
for i in range(36):
    ix=tr.group_id.to_numpy()==i
    group.append(dict(group=i,archived_vs_log=spearmanr(p[ix],l[ix]).statistic,
                  replay_vs_log=spearmanr(r[ix],l[ix]).statistic))
summary=dict(tv_old_replay=abs(p-r).sum()/2,tv_old_log=abs(p-l).sum()/2,tv_replay_log=abs(r-l).sum()/2,
             rho_old_log=np.mean([g['archived_vs_log'] for g in group]),rho_replay_log=np.mean([g['replay_vs_log'] for g in group]))
print(summary)
print(pd.DataFrame(stats).to_string(index=False))
pd.DataFrame(stats).to_csv(D/'nico_numerical.csv',index=False)
pd.DataFrame(group).to_csv(D/'nico_rho.csv',index=False)
(D/'nico_numerical.json').write_text(json.dumps(summary,indent=2))
