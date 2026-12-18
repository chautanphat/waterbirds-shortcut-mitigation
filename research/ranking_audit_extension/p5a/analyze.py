"""P5A CPU replay. From the extracted results run python protocol/analyze.py."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from scipy.stats import t
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def metric(df,p):
    g=df.group_id.to_numpy()
    assert len(p)==len(df) and np.issubdtype(p.dtype,np.integer) and 0<=p.min()<=p.max()<6
    ok=(df.y.to_numpy()==p)
    acc=100.0*(np.bincount(g,weights=ok)/np.bincount(g))
    assert len(acc)==36 and np.isfinite(acc).all()
    return acc,100*ok.mean()
def effects(x):
    # Prefix shape can contain image resamples. Last axes are seed, assignment.
    a,b,f=x[...,0],x[...,1],x[...,2]
    fresh=x[...,3:].mean(-1)
    all5=(b+4*fresh)/5
    for which,z in [('historical',b),('all5',all5),('fresh4',fresh)]:
        for key,v in [('B',z),('R',z-f),('G',a-z),('D',2*z-a-f)]:
            yield which,key,v
    yield 'fresh4_minus_historical','B',fresh-b
def interval(z):
    assert z.shape==(5,)
    m=z.mean();sd=z.std(ddof=1);h=t.ppf(.975,4)*sd/np.sqrt(5)
    return dict(mean=m,sd=sd,lo95=m-h,hi95=m+h,positive=int((z>0).sum()))
def analyze(d,root,out):
    out.mkdir(parents=True,exist_ok=True)
    read=lambda f:json.loads(f.read_bytes())
    for k,h in read(d/'bundle.json').items():assert sha(d/k)==h,k
    lock=read(root/'run_lock.json')
    assert lock['bundle']==sha(d/'bundle.json')
    ids=read(d/'protocol.json')['seeds']
    jobs=pd.read_csv(d/'matrix.csv')
    assert len(jobs)==20 and set(jobs.job_id)==set(lock['jobs'])=={f'B_{s}_r{r}' for s in ids for r in range(1,5)}
    data=pd.read_csv(d/'active.csv')
    va=data.query('split_name=="val_select"')
    te=data.query('split_name=="test"')
    assert (len(va),len(te))==(358,1792)
    checks=read(root/'checkpoint_lock.json')
    assert set(checks)==set(lock['jobs'])
    audit=[]
    for row in jobs.itertuples():
        k=row.job_id;c=checks[k]
        assert c['identity']==dict(job=k,vector=row.vector,bundle=lock['bundle'])
        for fn in ['history.json','trace.npz']:
            assert sha(root/k/fn)==c['files'][fn]
        hist=read(root/k/'history.json')
        assert len(hist)==100
        for e,h in enumerate(hist):
            assert h['epoch']==e
            acc,av=metric(va,np.asarray(h['pred']))
            np.testing.assert_allclose(acc,h['groups'])
            np.testing.assert_allclose([av,acc.min()],[h['avg'],h['wga']])
        best=max(range(100),key=lambda i:(hist[i]['wga'],hist[i]['avg'],-i))
        assert best==c['epoch']
        with np.load(root/k/'trace.npz') as tr:
            draws=tr['idx'];skips=tr['skip'];v=tr['v'];loss=tr['loss']
            assert draws.shape==v.shape==loss.shape==(100,5400)
            assert skips.shape==(100,43) and draws.min()>=0 and draws.max()<5400
            assert np.isfinite(loss).all()
            np.testing.assert_allclose(v[:,:5376],1/128,rtol=0,atol=1e-7)
            np.testing.assert_allclose(v[:,5376:],1/24,rtol=0,atol=1e-7)
            np.testing.assert_array_equal(skips.sum(1),[h['skipped'] for h in hist])
            np.testing.assert_allclose(np.add.reduceat(v.astype(float)*loss,np.arange(0,5400,128),axis=1).mean(1),[h['loss'] for h in hist],atol=1e-5,rtol=1e-5)
        audit.append(dict(job=k,epoch=best+1,seconds=c['seconds'],resume=c['resumed_at'],skips=int(skips.sum()),gpu=c['gpu'],vector=row.vector))
    pd.DataFrame(audit).to_csv(out/'training_audit.csv',index=False)
    print('Verified 20 checkpoints and 2,000 validation epochs. Evaluating held-out predictions.')
    old=np.load(d/'baseline.npz');new=np.load(root/'holdout.npz')
    for f in (old,new):np.testing.assert_array_equal(te.img_id,f['ids'])
    base=pd.read_csv(d/'baseline.csv').set_index(['job','stage'])
    groups=[];scores=[];contr=[];variance=[];bootrows=[]
    for stage in ('selected','e100'):
        records=[]
        for s in ids:
            row=[]
            for arm in ['A','B','F','r1','r2','r3','r4']:
                fresh=arm.startswith('r')
                job=f'B_{s}_{arm}' if fresh else f'P4A_CE_{arm}_{s}'
                p=(new if fresh else old)[job+'_'+stage]
                row.append(p)
                if not fresh:
                    v=base.loc[job,stage]
                    ag,av=metric(te,p);np.testing.assert_allclose([ag.min(),av],[v.wga,v.avg])
            records.append(row)
        preds=np.asarray(records)
        assert preds.shape==(5,7,1792)
        for sample,mask in [('primary',np.ones(len(te),bool)),('unique',~te.omit_in_unique_sensitivity.values)]:
            df=te[mask];pr=preds[:,:,mask]
            assert len(df)==(1792 if sample=='primary' else 1788)
            w=np.empty((5,7))
            for i,s in enumerate(ids):
                for j,arm in enumerate(['A','B','F','r1','r2','r3','r4']):
                    acc,av=metric(df,pr[i,j]);w[i,j]=acc.min()
                    common=dict(stage=stage,sample=sample,seed=s,arm=arm)
                    scores.append(dict(**common,wga=acc.min(),avg=av,worst4=np.sort(acc)[:4].mean(),worst_group=int(acc.argmin())))
                    for g,u in enumerate(acc):groups.append(dict(**common,group=g,accuracy=u,minimum=u==acc.min()))
            for scheme,variable,z in effects(w):
                contr.append(dict(stage=stage,sample=sample,scheme=scheme,effect=variable,**interval(z),**dict(zip(map(str,ids),z))))
            for scheme,cols in [('all5',[1,3,4,5,6]),('fresh4',[3,4,5,6])]:
                b=w[:,cols];k=len(cols)
                within=b.var(axis=1,ddof=1).mean()
                var_means=b.mean(1).var(ddof=1)
                variance.append(dict(stage=stage,sample=sample,scheme=scheme,k=k,within_seed_sd=np.sqrt(within),
                    sd_of_seed_means=np.sqrt(var_means),between_seed_var_mom=var_means-within/k,
                    median_range=np.median(np.ptp(b,axis=1)),**{f'sd_{s}':v for s,v in zip(ids,b.std(axis=1,ddof=1))}))
            if stage=='selected' and sample=='unique':
                rng=np.random.default_rng(515012026)
                right=(pr==df.y.to_numpy()).reshape(35,-1)
                minima=np.full((10000,35),100.)
                for g in range(36):
                    v=right[:,df.group_id.values==g];n=v.shape[1]
                    counts=rng.multinomial(n,np.full(n,1/n),size=len(minima))
                    minima=np.minimum(minima,(counts.astype(float)@v.T.astype(float))*(100/n))
                for scheme,var,u in effects(minima.reshape(-1,5,7)):
                    lo,hi=np.percentile(u.mean(1),[2.5,97.5])
                    bootrows.append(dict(scheme=scheme,effect=var,image_lo95=lo,image_hi95=hi))
    for name,rows in [('metrics',scores),('groups',groups),('shuffle_spread',variance),('image_intervals_selected_unique',bootrows),('contrasts',contr)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    c=pd.DataFrame(contr).query("stage=='selected' and sample=='primary'")
    print(c[['scheme','effect','mean','lo95','hi95','positive']].round(3).to_string(index=False))
    oldmeans=c.query("scheme=='historical'").set_index('effect')
    np.testing.assert_allclose(oldmeans.loc[['R','G','D'],'mean'],[12.97142857142857,-2.20408163265306,15.17551020408163])
    for scheme in ['all5','fresh4']:
        q=c[c.scheme==scheme].set_index('effect')
        r=q.loc['R','lo95']>0;d_pass=q.loc['D','lo95']>0
        print(scheme,'R interval above zero:',r,'D after R:',d_pass if r else 'not reached',
              'G sign:', 'positive' if q.loc['G','lo95']>0 else ('negative' if q.loc['G','hi95']<0 else 'unresolved'))
    print('Intervals use 5 training seeds. The two shuffle summaries share 20 fits and historical A/F.')
if __name__=='__main__':
    d=Path(__file__).resolve().parent
    analyze(d,d.parent,d.parent/'replayed')
