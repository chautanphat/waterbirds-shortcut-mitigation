"""Recreate CPU checks in POTER checkout, no training. All vectors are candidates."""
from pathlib import Path
import json,hashlib,os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.optimize import brentq
from scipy.stats import t,rankdata
if not __debug__: raise RuntimeError("Keep assertions enabled")
out=Path(__file__).resolve().parent
root=Path(os.environ.get("POTER_ROOT",out.parents[2]))
src=root/"research/ranking_audit_extension"
old=root/"paper_ot_rank_p3/analysis_package"
p1=src/"p1_clean"
def sha(b):return hashlib.sha256(b).hexdigest()
seeds=list(range(41001,41006))
def intervals(x):
    w=np.asarray(x,dtype=float)
    assert w.shape==(5,)
    h=t.ppf(.975,4)*w.std(ddof=1)/np.sqrt(5)
    return [w.mean(),w.mean()-h,w.mean()+h,*w]
stats=[]
def add(cohort,stage,loss,name,x):
    stats.append([cohort,stage,loss,name,*intervals(x)])
def paired(cohort,stage,loss,a,b,f):
    add(cohort,stage,loss,'R',b-f)
    if a is not None:
        add(cohort,stage,loss,'G',a-b)
        add(cohort,stage,loss,'R_minus_G_posthoc',2*b-a-f)
for ds in ['NICO_B2','Spawrious']:
    z=np.load(old/'analysis'/(ds+'.npz'))
    for i,loss in enumerate(['CE','FastDRO']):
        w=z['test'][i].mean(-1).min(-1)*100
        paired(ds+'_historical','selected',loss,w[:,4],w[:,2],w[:,0])
for sub in ['knn','waterbirds']:
    path=old/sub/'results'
    z=np.load(path/'predictions.npz')
    data=pd.read_csv(path/'test_order.csv')
    for (s,l),q in pd.read_csv(path/'metrics_per_seed.csv').groupby(['stage','loss']):
        m=q.sort_values(['seed','arm'])
        assert m.seed.tolist()==np.repeat(seeds,3).tolist()
        assert [x[0] for x in m.arm]==list('ABF')*5
        hits=np.array([z[k+'_'+s]==data.y.to_numpy() for k in m.job]).T
        vals=np.min([hits[ix].mean(0) for ix in data.groupby('group_id').indices.values()],axis=0)*100
        np.testing.assert_allclose(vals,m.wga)
        paired(sub,'selected' if s=='best' else 'epoch100',l,*vals.reshape(5,3).T)
for (s,l),q in pd.read_csv(old/'coefficient_audit/results/per_fit.csv').groupby(['stage','loss']):
    if s in ('e100','selected'):
        frame=q.pivot(index='seed',columns='arm',values='wga').loc[seeds]
        paired('P3_OT_filtered','epoch100' if s=='e100' else s,l,None,frame.B.values,frame.F.values)
pd.DataFrame(stats,columns=['cohort','stage','loss','contrast','estimate','lo95','hi95',*seeds]).to_csv(out/'existing_contrasts.csv',index=False)
# Candidate sampling distributions
checks=[]
def check(name,v,groups,y):
    a=v['A']
    class_mass=np.bincount(y,weights=a)
    np.testing.assert_allclose(class_mass,1/len(class_mass),rtol=0,atol=1e-12)
    Emax=1/np.sum((1/len(class_mass))**2/np.bincount(y))
    for k,x in v.items():
        assert np.all(np.isfinite(x)) and np.all(x>0)
        for g in np.unique(groups):np.testing.assert_array_equal(np.sort(x[groups==g]),np.sort(a[groups==g]))
        checks.append([name,k,1/(x@x),1/(x@x)/Emax,-np.expm1(len(x)*np.log1p(-x)).sum(),abs(x-a).sum()/2,abs(x-v['F']).sum()/2])
    np.savez(out/(name+'.npz'),**v,group_id=groups,y=y)
z=np.load(old/'waterbirds/protocol/assignments.npz')
a,g=z['A'],z['g']
y=g//2
E=1/(.25/np.bincount(y)).sum()
u=(np.bincount(g,weights=a)/np.bincount(g))[g]
s=np.sqrt((1/(.70*E)-u@u)/((a-u)@(a-u)))
assert 0<s<1
names=['A','F']+['B'+str(i) for i in seeds]
base={k:z[k] for k in names}
new={k:u+s*(x-u) for k,x in base.items()}
check('WB_043_replay',base,g,y)
check('WB_070_fixed_mass',new,g,y)
assert abs(1/(new['A']@new['A'])/E-.70)<1e-10
for k in names:np.testing.assert_allclose(np.bincount(g,weights=base[k]),np.bincount(g,weights=new[k]),atol=1e-12,rtol=0)
print('Waterbirds: s, ceiling',s,1/(u@u)/E)
np.save(out/'WB_ids.npy',z['ids'])
# Compare to ordinary temperature recalibration, without viewing any new test data.
def calibrate(scores,y,target):
    K=len(np.unique(y))
    E=1/np.sum((1/K)**2/np.bincount(y))
    def weights(temp):
        p=np.zeros(len(y))
        for label in range(K):
            h=scores[y==label]
            w=np.exp(-(h-h.min())/temp)
            w=np.minimum(w/w.mean(),20)
            p[y==label]=w/(K*w.sum())
        return p
    def err(temp):
        p=weights(temp)
        return 1/(p@p)/E-target
    grid=np.geomspace(.001,100,501)
    roots=[brentq(err,l,h,xtol=1e-12) for l,h in zip(grid,grid[1:]) if err(l)*err(h)<=0]
    temp=max(roots)
    assert abs(err(temp))<1e-9 and weights(temp).min()>0
    return weights(temp),temp
rows=[]
for target in [.25,.43,.70]:
    pv,T=calibrate(z['score'],y,target)
    if target==.43:np.testing.assert_allclose(pv,a,rtol=0,atol=1e-11)
    rows.append(['temperature',target,T,None,1/(pv@pv),*np.bincount(g,weights=pv)])
rows.append(['fixed_group_mass',.70,None,s,1/(new['A']@new['A']),*np.bincount(g,weights=new['A'])])
pd.DataFrame(rows,columns=['method','target','T','s','ess','group0','group1','group2','group3']).to_csv(out/'WB_mass.csv',index=False)
# NICO++ uses historical feature extraction and duplicate records. Recheck raw hashes before training.
mf=pd.read_csv(p1/'b2_manifest.csv')
train=mf[mf.split_name=='train']
ref=mf[(mf.split_name=='val_ref')&(mf.role=='C')]
assert (len(train),len(ref))==(5400,300)
meta=json.loads((p1/'features_manifest.json').read_text())
assert sha((p1/'features.npy').read_bytes())==meta['feature_file_sha256']
assert sha(pd.concat([train,ref]).img_id.to_numpy('<i8').tobytes())==meta['ordered_ids_sha256']
for mode in ['pixels','encoded']:
    dup=pd.read_csv(src/('p0_evidence/nico_duplicate_'+mode+'.csv'))
    drops=dup[(dup.split!='train')&dup[mode].isin(dup.loc[dup.split=='train',mode])]
    assert not set(ref.img_id)&set(drops.img_id)
    active=mf[(mf.split_name!='val_ref')|mf.img_id.isin(ref.img_id)].copy()
    active=active[~active.img_id.isin(drops.img_id)]
    assert active.groupby('split_name').size().to_dict()==dict(train=5400,val_ref=300,val_select=358,test=1792)
    rem=dup[dup.img_id.isin(active.img_id)]
    assert rem.groupby(mode).split.nunique().max()==1
    redundant=set(rem[rem.split=='test'].sort_values('img_id').loc[lambda f:f.duplicated(mode),'img_id'])
    assert len(redundant)==4
    if mode=='pixels':omit=redundant
    else:assert omit==redundant
    print('Within-split extra rows',mode,rem.groupby('split')[mode].apply(lambda z:len(z)-z.nunique()).to_dict())
active['omit_in_unique_sensitivity']=active.img_id.isin(omit)
active[['img_id','y','group_id','split_name','omit_in_unique_sensitivity']].to_csv(out/'NICO_active_candidate.csv',index=False)
x=np.load(p1/'features.npy')
y=train.y.to_numpy()
g=train.group_id.to_numpy()
ids=train.img_id.to_numpy()
score=np.empty(len(train))
logs=[]
for k in range(6):
    ix=np.flatnonzero(y==k)
    jj=len(train)+np.flatnonzero(ref.y.to_numpy()==k)
    cost=cdist(x[ix],x[jj],metric='sqeuclidean')
    reg=.03*cost.mean()
    kernel=-cost/reg
    n,m=kernel.shape
    v=np.zeros(m)
    for step in range(1,10001):
        u=-np.log(n)-logsumexp(kernel+v,axis=1)
        v=-np.log(m)-logsumexp(kernel+u[:,None],axis=0)
        if step%10==0:
            plan=np.exp(kernel+u[:,None]+v)
            e1=abs(plan.sum(1)-1/n).sum()
            e2=abs(plan.sum(0)-1/m).sum()
            if max(e1,e2)<1e-10:break
    assert max(e1,e2)<1e-10
    centered=reg*(u-np.median(u))
    mad=np.median(abs(centered))
    assert mad>0
    score[ix]=centered/mad
    logs.append([k,n,m,reg,step,e1,e2,mad])
pd.DataFrame(logs,columns=['class','train','ref','eps','steps','row_L1','col_L1','mad']).to_csv(out/'NICO_solver.csv',index=False)
a,T=calibrate(score,y,.43)
vec={'A':a,'F':a.copy()}
for group in range(36):
    ix=np.flatnonzero(g==group)
    ordered=ix[np.lexsort((ids[ix],a[ix]))]
    vec['F'][ordered]=a[ordered[::-1]]
for seed in seeds:
    rng=np.random.default_rng(seed)
    b=a.copy()
    for group in range(36):
        ix=np.flatnonzero(g==group)
        b[ix]=rng.permutation(a[ix])
    vec['B'+str(seed)]=b
check('NICO_OT_043',vec,g,y)
np.savez(out/'NICO_meta.npz',ids=ids,score=score,T=T,quantile=pd.Series(a).groupby(g).transform(lambda z:(rankdata(z)-.5)/len(z)).to_numpy())
past=np.load(src/'p3_b2/four_parts/assignments.npz')
np.testing.assert_array_equal(past['ids'],ids)
print('NICO TV from archived A:',abs(a-past['p']).sum()/2,'T:',T)
pd.DataFrame(checks,columns=['design','assignment','ESS','ratio','expected_distinct','TV_from_A','TV_from_F']).to_csv(out/'sampler_checks.csv',index=False)
print('CPU checks passed. No classifier trained.')
