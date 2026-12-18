"""Held-out paired test summaries after validation-only checkpoint selection."""
import json
import numpy as np
import pandas as pd
from scipy.stats import t

def analyze(D,root,out):
    table=pd.read_csv(D/'active.csv')
    te=table[table.split_name=='test'].reset_index(drop=True)
    jobs=pd.read_csv(D/'matrix.csv')
    lock=json.loads((root/'checkpoint_lock.json').read_text())
    metrics=[];groups=[];audit=[]
    with np.load(root/'holdout.npz',allow_pickle=False) as p:
        np.testing.assert_array_equal(p['ids'],te.img_id)
        for r in jobs.itertuples():
            rec=lock[r.job_id]
            audit.append(dict(job=r.job_id,lane=r.lane,seed=r.seed,arm=r.arm,seconds=rec['seconds'],
                             gpu=rec['gpu'],resumed_after=rec['resumed_at'],selected_epoch=rec['epoch']+1))
            for stage in ('selected','e100'):
                pred=p[r.job_id+'_'+stage]
                assert len(pred)==len(te)==1792 and np.all(pred<6)
                for sample,ix in [('primary',np.ones(len(te),bool)),('unique',~te.omit_in_unique_sensitivity.to_numpy(dtype=bool))]:
                    assert ix.sum()==(1792 if sample=='primary' else 1788)
                    g=te.group_id.to_numpy()[ix]
                    ok=te.y.to_numpy()[ix]==pred[ix]
                    n=np.bincount(g,minlength=36);assert min(n)>0
                    acc=100*np.bincount(g,weights=ok,minlength=36)/n
                    meta=dict(sample=sample,stage=stage,seed=r.seed,arm=r.arm,epoch=rec['epoch']+1 if stage=='selected' else 100)
                    metrics.append(dict(**meta,wga=acc.min(),macro=acc.mean(),micro=ok.mean()*100,worst_groups='|'.join(map(str,np.flatnonzero(acc==acc.min())))))
                    for j,x in enumerate(acc):groups.append(dict(**meta,group=j,n=n[j],accuracy=x))
    per=pd.DataFrame(metrics);paired=[];summary=[]
    for (sample,stage),sub in per.groupby(['sample','stage']):
        for metric in ('wga','macro','micro'):
            a=sub.pivot(index='seed',columns='arm',values=metric)[list('ABF')].copy()
            assert a.shape==(5,3) and np.isfinite(a.to_numpy()).all()
            a['R']=a.B-a.F;a['G']=a.A-a.B;a['D']=a.R-a.G;a['A_minus_F']=a.A-a.F
            np.testing.assert_allclose(a.A_minus_F,a.R+a.G,atol=1e-9)
            info=dict(sample=sample,stage=stage,metric=metric)
            for seed,row in a.iterrows():paired.append(dict(**info,seed=seed,**row.to_dict()))
            for effect,x in a.items():
                sd=x.std(ddof=1);m=x.mean();margin=t.ppf(.975,4)*sd/np.sqrt(5)
                summary.append(dict(**info,effect=effect,mean=m,sd=sd,lo95=m-margin,hi95=m+margin,n=5,positive=int((x>0).sum())))
    for name,data in [('metrics',per),('groups',groups),('paired',paired),('summary',summary),('training_audit',audit)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
