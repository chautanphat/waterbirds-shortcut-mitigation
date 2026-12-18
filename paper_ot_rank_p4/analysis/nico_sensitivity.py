"""P4A/B only. Run python nico_sensitivity.py P4ABC_joint protocol."""
import sys,json
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import t
h,d=map(Path,sys.argv[1:3])
m=pd.read_csv(h/'metrics.csv').query("block!='P4C'")
test=pd.read_csv(d/'active.csv').query("split_name=='test'").reset_index(drop=True)
names=pd.read_csv(d/'nico.csv').drop_duplicates('group_id').set_index('group_id').sort_index()
gname=(names.class_name+'/'+names.context_name).to_dict()
pred=np.load(h/'predictions.npz',allow_pickle=False)
for part in [1,2,3]: np.testing.assert_array_equal(pred['ids_'+str(part)],test.img_id)
metrics=m.query("test=='primary'").copy()
metrics['model']=metrics.block+'_'+metrics.loss
mods=['P4A_CE','P4A_FastDRO','P4B_CE']
seeds=list(range(41001,41006))
groups=pd.read_csv(h/'groups.csv').query("not job.str.startswith('P4C')",engine='python')
groups['group_name']=groups.group.map(gname)
groups=groups.merge(metrics[['job','model','seed','arm']].drop_duplicates(),on='job',validate='many_to_one')
groupmeans=groups.groupby(['stage','test','model','arm','group_name']).agg(accuracy=('accuracy','mean'),min_count=('worst','sum')).reset_index()
groupmeans.to_csv(h.parent/'NICO_named_group_means.csv',index=False)
print(groupmeans.query("stage=='selected' and test=='primary' and min_count>0").round(3).to_string(index=False))
tov=pd.read_csv(h/'turnover.csv').query("block!='P4C'")
print(tov.query("stage=='selected' and test=='primary'").groupby(['block','loss'])[['old_gain','gap','G']].mean())
print(metrics.query("stage=='selected'").groupby(['model','arm']).epoch.agg(['min','median','max']))
def contrasts(w):
    ans={}
    for i,k in enumerate(mods):
        a,b,f=[w[...,i,:,j] for j in range(3)]
        for v,x in [('R',b-f),('G',a-b),('D',2*b-a-f),('A-F',a-f)]:ans[k,v]=x
    for v in ['R','G','D','A-F']:
        for i in [1,2]:ans[mods[i]+' minus P4A_CE',v]=ans[mods[i],v]-ans[mods[0],v]
    return ans
out=[]
for stage in ['selected','e100']:
    labels=[f'{k}_{a}_{s}_{stage}' for k in mods for s in seeds for a in 'ABF']
    hits=np.stack([pred[tag]==test.y.values for tag in labels],axis=1)
    for ev in ['unique','primary']:
        rng=np.random.default_rng(20261215)
        ok=~test.omit_in_unique_sensitivity.values if ev=='unique' else np.ones(len(test),bool)
        assert ok.sum()==(1788 if ev=='unique' else 1792)
        boot=np.ones((10000,45))
        point=np.ones(45)
        for g in range(36):
            x=hits[(test.group_id.values==g)&ok]
            n=len(x)
            point=np.minimum(point,x.mean(0))
            for l in range(0,10000,500):
                q=x[rng.integers(n,size=(500,n))].mean(1)
                np.minimum(boot[l:l+500],q,out=boot[l:l+500])
        meta=m.query('stage==@stage and test==@ev').set_index('job')
        np.testing.assert_allclose(point*100,[meta.loc[q.rsplit('_',1)[0],'wga'] for q in labels])
        eff=contrasts(100*point.reshape(3,5,3))
        eboot=contrasts(100*boot.reshape(-1,3,5,3))
        for key,vals in eff.items():
            avg=vals.mean()
            half=t.ppf(.975,4)*vals.std(ddof=1)/np.sqrt(5)
            a,b=np.percentile(eboot[key].mean(1),[2.5,97.5])
            out.append([stage,ev,*key,avg,avg-half,avg+half,a,b,*vals])
df=pd.DataFrame(out,columns=['stage','test','model','contrast','mean','seed_low','seed_high','image_low','image_high',*seeds])
df.to_csv(h.parent/'NICO_paired_sensitivity.csv',index=False)
print(df.query("stage=='selected' and test=='unique' and contrast!='A-F'").round(3).to_string(index=False))
metrics.groupby(['stage','model','arm'])[['wga','avg','worst4','Q5_uniform','Q5_coeff','U']].mean().to_csv(h/'mean_metrics.csv')