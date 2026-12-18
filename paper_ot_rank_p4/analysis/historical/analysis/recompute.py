"""Reproduce the numerical exhibits. Run with Python 3, NumPy, SciPy and pandas."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t,rankdata

root=Path(__file__).resolve().parent
arms=['F','Neg','B','Pos','A']
datasets=['Spawrious','NICO_B2']
losses=['CE','FastDRO']
def verify_orders(x,sp):
    # x is [seed, assignment, member] in original dataset order.
    a=x[0,4]
    order=np.argsort(a,kind='stable')
    r=rankdata(a)-(1 if sp else 0)
    for v in x:
        np.testing.assert_array_equal(v[4],a)
        np.testing.assert_array_equal(v[0,order],a[order[::-1]])
        s=rankdata(v[2])-(1 if sp else 0)
        for j,sign in [(1,-1),(3,1)]:
            left,right=0.,1.
            dist=np.inf
            for i in range(26):
                alpha=(left+right)/2 if i else 0.
                z=(1-alpha)*s+sign*alpha*r
                out=np.empty_like(a)
                out[np.argsort(z,kind='stable')]=a[order]
                # Use each original implementation's arithmetic at exact ties.
                if sp:
                    n=len(a)
                    rho=1.-6.*((r-(rankdata(out)-1))**2).sum()/(n*(n*n-1))
                else:
                    rho=np.corrcoef(r,rankdata(out))[0,1]
                delta=abs(rho-sign*.5)
                if delta<dist:
                    best=out
                    dist=delta
                if not i:continue
                if sign*rho<.5:left=alpha
                else:right=alpha
            np.testing.assert_array_equal(v[j],best)
def interval(x):
    u=x.mean()
    h=t.ppf(.975,4)*x.std(ddof=1)/np.sqrt(5)
    return u,u-h,u+h
def resample(a):
    # Identical sampled images for every fit. Recompute each minimum first.
    rng=np.random.default_rng(20261214)
    x=a[:,:,[0,2]].reshape(20,*a.shape[-2:]).transpose(1,2,0)
    g,n=x.shape[:2]
    low=np.full((10000,20),n,dtype=np.int16)
    for row in x:
        for start in range(0,10000,500):
            idx=rng.integers(n,size=(500,n))
            cnt=row[idx].sum(1,dtype=np.int16)
            low[start:start+500]=np.minimum(low[start:start+500],cnt)
    w=low.reshape(-1,2,5,2).mean(2)*100/n
    gaps=w[:,:,1]-w[:,:,0]
    return np.percentile(np.c_[gaps,gaps[:,1]-gaps[:,0]],[2.5,97.5],axis=0)
def main():
    stats=[]; alloc=[]; runs=[]; cells=[]; checks=[]
    for d in datasets:
        z=np.load(root/(d+'.npz'))
        p,g=z['p'],z['train_group']
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-12)
        corr=[]
        for group in np.unique(g):
            v=p[:,:,g==group]
            assert (np.sort(v)==np.sort(v[0,-1])).all()
            verify_orders(v,d=='Spawrious')
            r=rankdata(v,axis=-1)
            r-=r.mean(-1,keepdims=True)
            r/=np.linalg.norm(r,axis=-1,keepdims=True)
            corr.append((r*r[0,-1]).sum(-1))
        rho=np.mean(corr,axis=0)
        for s in range(5):
            for j,arm in enumerate(arms):
                u=p[s,j]
                alloc.append([d,41001+s,arm,rho[s,j],abs(u-p[s,-1]).sum()/2,
                              1/(u@u),-np.expm1(len(u)*np.log1p(-u)).sum()])
        for split in ['test','validation_audit']:
            if split not in z:continue
            a=z[split]
            acc=a.mean(-1)*100
            assert np.all((a==1)|(a==0))
            for h,loss in enumerate(losses):
                for j,arm in enumerate(arms):
                    for k,(y,c) in enumerate(zip(z['classes'],z['context'])):
                        cells.append([d,split,loss,arm,y,c,(g==k).sum(),p[0,-1,g==k].sum(),acc[h,:,j,k].mean(),
                                      np.sum(acc[h,:,j,k]==acc[h,:,j].min(-1))])
            metrics={'WGA':acc.min(-1),'Worst4':np.sort(acc,axis=-1)[...,:4].mean(-1),'Overall':acc.mean(-1)}
            if d=='NICO_B2':
                old=acc[0,:,:,34]
                assert z['classes'][34]=='landways' and z['context'][34]=='water'
                np.testing.assert_allclose(old[:,2],metrics['WGA'][0,:,2])
                gain=old[:,4]-old[:,2]
                gap=old[:,4]-metrics['WGA'][0,:,4]
                pd.DataFrame(dict(seed=range(41001,41006),old_group_gain=gain,
                    gap_to_new_minimum=gap,WGA_change=gain-gap)).round(6).to_csv(root/'switch.csv',index=False)
            for y in np.unique(z['classes']):
                metrics['omit_'+y]=acc[...,z['classes']!=y].min(-1)
            for label,w in metrics.items():
                for h,loss in enumerate(losses):
                    for s in range(5):
                        runs.append([d,split,loss,label,s+41001,*w[h,s]])
                for j,k in [(2,0),(4,2),(4,0),(3,1),(3,4)]:
                    x,y=w[:,:,j]-w[:,:,k]
                    for kind,values in zip(losses+['interaction'],[x,y,y-x]):
                        stats.append([d,split,label,arms[j]+'-'+arms[k],kind,*interval(values),*values])
            if split=='test':
                lo,hi=resample(a)
                for label,left,right in zip(losses+['interaction'],lo,hi):
                    checks.append([d,label,left,right])
    for name,rows,cols in [('contrasts',stats,'dataset split metric contrast loss mean lo hi s1 s2 s3 s4 s5'),
                          ('by_seed',runs,'dataset split loss metric seed '+' '.join(arms)),
                          ('sampler',alloc,'dataset seed arm rho tv ess coverage'),
                          ('groups',cells,'dataset split loss arm class context train_n mass mean_acc times_at_min_including_ties'),
                          ('test_resampling',checks,'dataset loss lo hi')]:
        pd.DataFrame(rows,columns=cols.split()).round(8).to_csv(root/(name+'.csv'),index=False)
if __name__=='__main__':main()

