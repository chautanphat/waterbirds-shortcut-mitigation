from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from scipy.stats import t
def analyze(D,root,out):
    jobs=pd.read_csv(D/'matrix.csv')
    df=pd.read_csv(D/'manifest.csv')
    locked=json.loads((root/'checkpoint_lock.json').read_text())
    hold=np.load(root/'holdout.npz')
    records=[]; digests=[]; robust=[]
    for r in jobs.itertuples():
        trace=np.load(root/r.job_id/'trace.npz')
        draws=trace['idx'].astype('<i2')
        assert draws.shape==(100,2000)
        digests.append(dict(seed=r.seed,arm=r.arm,draw_sha256=hashlib.sha256(draws.tobytes()).hexdigest(),
                            skipped=int(trace['skip'].sum()),unique_avg=np.mean([len(np.unique(a)) for a in draws])))
        # Give every completed update the same weight including the short last batch.
        coeff=trace['v'].astype(float)
        skipped=trace['skip'].astype(bool)
        assert coeff.shape==draws.shape and skipped.shape==(100,16)
        ess=[]; active=[]; shift=[]
        raw_loss=trace['loss']
        for j,start in enumerate(range(0,2000,128)):
            ok=~skipped[:,j]
            v=coeff[ok,start:start+128]
            losses=raw_loss[ok,start:start+128].astype(float)
            ess.extend(1/(v.shape[1]*(v*v).sum(1)))
            active.extend((v>0).mean(1))
            shift.extend(((v-1/v.shape[1])*losses).sum(1))
        assert len(ess)>0 and min(ess)>.4999 and min(shift)>-1e-4
        robust.append(dict(seed=r.seed,arm=r.arm,updates=len(ess),mean_batch_ess_ratio=np.mean(ess),
                           active_fraction=np.mean(active),mean_loss_uplift_on_same_batch=np.mean(shift)))
        trace.close()
        for name,split in [('test','test'),('audit','validation_audit')]:
            tab=df[df.split==split]
            np.testing.assert_array_equal(hold[name+'_ids'],tab.index.to_numpy())
            counts=np.bincount(tab.group)
            assert len(counts)==16 and counts.min()>0
            for tag in ['selected','e100']:
                yhat=hold[name+'_'+r.job_id+'_'+tag]
                assert yhat.shape==(len(tab),) and yhat.max()<4
                hit=yhat==tab.y.to_numpy()
                acc=100*np.bincount(tab.group,weights=hit)/counts
                records.append(dict(split=name,stage=tag,seed=r.seed,arm=r.arm,
                    epoch=1+locked[r.job_id]['epoch'] if tag=='selected' else 100,
                    wga=acc.min(),micro=100*hit.mean(),worst4=np.sort(acc)[:4].mean(),
                    **{f'group_{i}':v for i,v in enumerate(acc)}))
    hold.close()
    pd.DataFrame(robust).to_csv(out/'robust.csv',index=False)
    pd.DataFrame(digests).to_csv(out/'draws.csv',index=False)
    fits=pd.DataFrame(records)
    fits.to_csv(out/'fits.csv',index=False)
    paired=fits.pivot(index=['split','stage','seed'],columns='arm',values='wga').reset_index()
    paired['G']=paired.A-paired.B
    paired['R']=paired.B-paired.F
    paired['D']=paired.R-paired.G
    paired.to_csv(out/'paired.csv',index=False)
    rows=[]
    for (split,stage),q in paired.groupby(['split','stage']):
        assert len(q)==5 and q.seed.nunique()==5
        for var in ['R','G','D']:
            mean=q[var].mean()
            half=t.ppf(.975,4)*q[var].std(ddof=1)/np.sqrt(5)
            rows.append(dict(split=split,stage=stage,contrast=var,mean_pp=mean,lo95=mean-half,hi95=mean+half,n=5))
    pd.DataFrame(rows).to_csv(out/'intervals.csv',index=False)


