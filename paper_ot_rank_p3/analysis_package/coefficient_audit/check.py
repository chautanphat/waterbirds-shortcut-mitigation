"""Recompute all P3 contrasts from the raw trace and held-out predictions."""
import io, json, hashlib, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

root = Path(__file__).resolve().parent
out = root/'results'
old = root.parent/'knn'/'results'
data = pd.read_csv(out/'test_order.csv')
pd.testing.assert_frame_equal(data,pd.read_csv(old/'test_order.csv'))
probs = np.load(root/'protocol/assignments.npz',allow_pickle=False)
previous = np.load(old/'predictions.npz',allow_pickle=False)
q5 = probs['quantile'] >= .8
assert q5.sum()==1081
locks = json.loads((out/'joint_lock.json').read_text())
rows = []
draws = {}
for part in range(1,5):
    fp = root/'inputs'/f'NICO_P3x4_part{part}_results.zip'
    assert hashlib.sha256(fp.read_bytes()).hexdigest()==locks[str(part)]
    with zipfile.ZipFile(fp) as z:
        for path in z.namelist():
            if path.startswith('protocol/'):
                assert z.read(path)==(root/path).read_bytes()
        with np.load(io.BytesIO(z.read('holdout.npz')),allow_pickle=False) as preds:
            assert np.array_equal(preds['ids'],data.img_id)
            for job,entry in json.loads(z.read('checkpoint_lock.json')).items():
                loss,arm,seed = job.split('_')
                with np.load(io.BytesIO(z.read(job+'/trace.npz')),allow_pickle=False) as trace:
                    indices = trace['idx']
                    assert (indices>=0).all() and (indices<5400).all()
                    key = arm,seed
                    token = hashlib.sha256(indices.tobytes()).hexdigest()
                    assert draws.setdefault(key,token)==token
                    hit = q5[indices]
                    valid = ~trace['skip']
                    starts = np.arange(0,5400,128)
                    sizes = np.diff(np.r_[starts,5400])
                    unif = np.add.reduceat(hit.astype(float),starts,axis=1)/sizes
                    weighted = np.add.reduceat(hit*trace['v'].astype(float),starts,axis=1)
                for tag,n in [('e025',25),('e050',50),('e075',75),('e100',100),('selected',entry['epoch']+1)]:
                    pred = preds[job+'_'+tag]
                    scores = (data.y==pred).groupby(data.group_id).mean()*100
                    assert len(scores)==36
                    if arm=='B' and tag in ('selected','e100'):
                        ext = 'best' if tag=='selected' else 'last'
                        assert np.array_equal(pred,previous[loss+'_B_shared_'+seed+'_'+ext])
                    share = lambda x: 100*x[:n][valid[:n]].mean()
                    rows.append(dict(stage=tag,job=job,seed=int(seed),arm=arm,loss=loss,wga=scores.min(),
                        avg=100*np.mean(data.y==pred),worst4=scores.nsmallest(4).mean(),
                        Q5_uniform_pp=share(unif),Q5_coeff_pp=share(weighted),U=share(weighted-unif)))
table = pd.DataFrame(rows).set_index(['stage','job']).sort_index()
ref = pd.read_csv(out/'per_fit.csv').set_index(['stage','job']).sort_index()
assert len(table)==100 and len(draws)==10 and table.index.equals(ref.index)
for col in ['wga','avg','worst4','Q5_uniform_pp','Q5_coeff_pp','U']:
    np.testing.assert_allclose(table[col],ref[col],atol=1e-8,rtol=0)
contrasts = pd.read_csv(out/'contrasts.csv').set_index(['stage','contrast'])
assert len(contrasts)==30
for stage in table.index.unique('stage'):
    frame=table.loc[stage]
    u=frame.query("loss=='FastDRO'").pivot(index='seed',columns='arm',values='U')
    w=frame.pivot(index='seed',columns=['loss','arm'],values='wga')
    r=w.xs('B',axis=1,level=1)-w.xs('F',axis=1,level=1)
    for metric,x in [('U_F',u.F),('U_B',u.B),('U_F_minus_B',u.F-u.B),('R_CE',r.CE),
                     ('R_FastDRO',r.FastDRO),('I_R',r.FastDRO-r.CE)]:
        expected=contrasts.loc[(stage,metric)]
        half=t.ppf(.975,4)*x.sem()
        np.testing.assert_allclose(expected[['mean','lo','hi']+['s'+str(k) for k in x.index]],
            [x.mean(),x.mean()-half,x.mean()+half,*x],atol=1e-8,rtol=0)
print('Verified 100 evaluation records, 30 paired contrasts, identical sampled indices across losses,')
print('and agreement with all 10 earlier shuffle fits at selected and final checkpoints.')
