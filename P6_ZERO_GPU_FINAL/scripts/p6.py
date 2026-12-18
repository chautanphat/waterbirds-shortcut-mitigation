"""P6. CPU-only audit of the retained P5A fits. No training or model selection."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from scipy.stats import t,rankdata
from scipy.spatial.distance import cdist
base=Path(__file__).resolve().parents[1];src=base/'inputs';out=base/'results';fig=base/'figures'
for f in (out,fig): f.mkdir(exist_ok=True,parents=True)
ids=np.arange(41001,41006)
classes='Mammals Birds Plants Airways Waterways Landways'.split()
contexts='Rock Grass Dim Outdoor Water Autumn'.split()
schemes={'historical':[1],'all5':[1,3,4,5,6],'fresh4':[3,4,5,6]}
def save(rows,name):
    z=pd.DataFrame(rows);z.to_csv(out/('p6_'+name+'.csv'),index=False);return z
def stats(x):
    assert x.shape==(5,)
    m=x.mean();h=x.std(ddof=1)*t.ppf(.975,4)/np.sqrt(5)
    return dict(mean=m,lo=m-h,hi=m+h,pos=int((x>1e-9).sum()),neg=int((x< -1e-9).sum()),**dict(zip(map(str,ids),x)))
def effects(x,cols):
    A=x[:,0];B=x[:,cols].mean(1);F=x[:,2]
    np.testing.assert_allclose((B-F)+(A-B),A-F,atol=1e-11)
    return dict(A=A,B=B,F=F,R=B-F,G=A-B,D=2*B-A-F,AF=A-F)
def short(x,cols):
    q=effects(x,cols)
    return dict(**{v:q[v].mean() for v in 'ABF'},**stats(q['G']))
manifest=pd.read_csv(src/'active.csv')
train=manifest.query("split_name=='train'");ref=manifest.query("split_name=='val_ref'")
test=manifest.query("split_name=='test'")
y=test.y.values;g=test.group_id.values
assert np.array_equal(g//6,y)
old,new=[np.load(src/n) for n in ('baseline.npz','holdout.npz')]
for data in (old,new):np.testing.assert_array_equal(data['ids'],test.img_id)
stages=['selected','e100'];schemes4=list(schemes)
def predictions(stage):
    return np.array([[old[f'P4A_CE_{arm}_{s}_{stage}'] for arm in 'ABF']+[new[f'B_{s}_r{b}_{stage}'] for b in range(1,5)] for s in ids])
rows=[];groups=[];conf=[];heads=[]
refgroups=pd.read_csv(src/'groups.csv')
for stage in stages:
    pred=predictions(stage)
    assert pred.shape==(5,7,1792) and pred.min()>=0 and pred.max()<6
    # Probabilities of each prediction conditioned on the true group or true class.
    def cm(labels,k):
        return np.array([100*(pred[:,:,labels==k]==i).mean(-1) for i in range(6)])
    subgroup=np.array([cm(g,k) for k in range(36)])
    whole=np.array([cm(y,k) for k in range(6)])
    np.testing.assert_allclose(whole.sum(1),100)
    H=subgroup[np.arange(36),np.arange(36)//6]
    source=refgroups.query("stage==@stage and sample=='primary'")
    np.testing.assert_allclose(H.transpose(1,2,0),source.accuracy.values.reshape(5,7,36))
    macro=H.reshape(6,6,5,7).mean(1)
    for scheme,cols in schemes.items():
        key=dict(stage=stage,scheme=scheme)
        for c,name in enumerate(classes):
            rows.append(dict(**key,label=name,n=(y==c).sum(),**short(macro[c],cols)))
            for h in range(6):
                idx=c*6+h
                groups.append(dict(**key,label=name,context=contexts[h],group=idx,n=(g==idx).sum(),**short(H[idx],cols)))
            for ctx,data in [('All',whole[c]),('Macro',subgroup[6*c:6*c+6].mean(0))]+[(contexts[h],subgroup[6*c+h]) for h in range(6)]:
                for b,other in enumerate(classes):
                    conf.append(dict(**key,label=name,context=ctx,predicted=other,**short(data[b],cols)))
        for k,x in effects(H.min(0),cols).items(): heads.append(dict(**key,effect=k,**stats(x)))
        np.testing.assert_allclose(effects(macro.mean(0),cols)['G'],effects(H.mean(0),cols)['G'],atol=1e-9)
cl=save(rows,'class_level_effects');gr=save(groups,'context_level_effects');cf=save(conf,'confusion_shift')
np.testing.assert_allclose(cf.groupby(['stage','scheme','label','context'])['mean'].sum(),0,atol=1e-9)
head=save(heads,'shuffle_effects')
for row in pd.read_csv(src/'contrasts.csv').query("sample=='primary' and scheme!='fresh4_minus_historical'").itertuples():
    q=head[(head.stage==row.stage)&(head.scheme==row.scheme)&(head.effect==row.effect)].iloc[0]
    np.testing.assert_allclose([q['mean'],q.lo,q.hi],[row.mean,row.lo95,row.hi95])
fits=pd.read_csv(src/'fits.csv').query("sample=='primary'");effects0=[]
for (stage,setting),part in fits.groupby(['stage','setting']):
    x=part.pivot(index='seed',columns='arm',values='W')[list('ABF')].values
    for k,u in effects(x,[1]).items():effects0.append(dict(stage=stage,setting=setting,effect=k,**stats(u)))
raw=save(effects0,'all_settings')
print(cl.query("scheme=='all5' or label=='Airways'").round(2).to_string(index=False))
print(gr.query("stage=='selected' and (label=='Airways' or (label=='Plants' and context=='Dim'))").pivot(index=['label','context'],columns='scheme',values='mean').round(2))
print(cf.query("stage=='selected' and ((label=='Airways' and context=='All') or (label=='Plants' and context=='Dim'))").pivot(index=['label','predicted'],columns='scheme',values='mean').round(2))

# Recipient properties. Keep the same record identity when comparing assignments.
v=np.load(src/'nico.npz');N=len(train);group=train.group_id.values;labels=train.y.values
np.testing.assert_array_equal(v['ids'],train.img_id);np.testing.assert_array_equal(v['g'],group)
a=v['A'];f=v['F'];probs={'A':a,'F':f}
for s in ids:probs[f'B{s}_r0']=v['B'+str(s)]
for row in pd.read_csv(src/'matrix.csv').itertuples():
    rng=np.random.default_rng([51501,row.seed,row.rep]);b=a.copy()
    for k in range(36):
        ix=group==k;b[ix]=rng.permutation(a[ix])
    assert hashlib.sha256(b.tobytes()).hexdigest()==row.vector
    probs[f'B{row.seed}_r{row.rep}']=b
duplicates=pd.read_csv(src/'duplicates.csv').set_index('img_id')
photo=pd.factorize(pd.Series([duplicates.at[i,'pixels'] if i in duplicates.index else str(i) for i in v['ids']]))[0]
cnt=np.bincount(photo);dup=cnt[photo]>1
assert len(cnt)==N-43
records=train[['img_id','y','group_id']].copy()
records['photo']=photo;records['copies']=cnt[photo];records['rank_A_ascending']=records.assign(prob=a).groupby('group_id').prob.rank(method='average')
def incl(q):return -np.expm1(N*np.log1p(-q))
duplicate_rows=[]
for arm,q in probs.items():
    ph=np.bincount(photo,weights=q)
    duplicate_rows.append(dict(arm=arm,dup_mass_pct=100*q[dup].sum(),dup_draws=N*q[dup].sum(),record_coverage=incl(q).sum(),photo_coverage=incl(ph).sum(),dup_photo_coverage=incl(ph[cnt>1]).sum()))
    records['draws_'+arm]=N*q;records['inclusion_'+arm]=incl(q)
dr=save(duplicate_rows,'duplicate_exposure')
assert dr.record_coverage.std()<1.e-9
print('duplicate photos, rows, groups crossing:',sum(cnt>1),sum(dup),(records.groupby('photo').group_id.nunique()>1).sum())
print(records[dup].groupby('group_id').size().to_dict())
print(dr.iloc[:2].round(4));print(dr.iloc[2:].mean(numeric_only=True))
# Optional raw feature file, or verified per-record derived descriptors.
features=src/'features.npy';meta=json.loads((src/'features_manifest.json').read_text())
assert hashlib.sha256(np.r_[train.img_id.values,ref.img_id.values].astype('<i8').tobytes()).hexdigest()==meta['ordered_ids_sha256']
if features.exists():
    assert hashlib.sha256(features.read_bytes()).hexdigest()==meta['feature_file_sha256']
    X=np.load(features).astype(float);assert X.shape==(5700,2048) and np.isfinite(X).all()
    Z=X[:N];refs=X[N:];D=np.empty((N,50));center=np.zeros(N);radius=np.zeros(N)
    for c in range(6):
        ii=labels==c;zz=Z[ii];D[ii]=cdist(zz,refs[ref.y.values==c],'sqeuclidean')
        center[ii]=np.square(zz-zz.mean(0)).sum(1)
    for k in range(36):
        ii=group==k;zz=Z[ii];radius[ii]=np.square(zz-zz.mean(0)).sum(1)
    props=pd.DataFrame(dict(id=v['ids'],ref_mean=D.mean(1),nearest5=np.sort(D)[:,:5].mean(1),class_center=center,group_center=radius,nearest_ref=D.argmin(1)))
    props.to_csv(src/'descriptors.csv',index=False)
props=pd.read_csv(src/'descriptors.csv');np.testing.assert_array_equal(props.id,v['ids'])
for k in props.columns[1:]: records[k]=props[k].values
save(records,'weight_recipient_diagnostics')
rows=[];tops=[]
for k in range(36):
    ix=np.where(group==k)[0];mass=a[ix].sum();top=ix[np.argmax(a[ix])]
    for key,q in probs.items():
        i=ix[np.argmax(q[ix])]
        tops.append(dict(group=k,arm=key,recipient=int(v['ids'][i]),copies=cnt[photo[i]],top_draws=N*q[i],old_top_id=int(v['ids'][top]),old_top_draws=N*q[top],old_top_inclusion=incl(q[top])))
    for prop in props.columns[1:-1]:
        val=props[prop].values[ix];avg=val.mean()
        rows.append(dict(group=k,label=classes[k//6],context=contexts[k%6],mass=mass,n=len(ix),prop=prop,duplicate_rows=int(dup[ix].sum()),null=avg,**{name:val@q[ix]/mass for name,q in probs.items()}))
save(tops,'top_recipients');geo=save(rows,'reference_distance_diagnostics')
geo['B25']=geo.filter(regex='^B4').mean(axis=1)
for arm in ['A','B25','F']:geo[arm]=100*(geo[arm]/geo['null']-1)
geoavg=save(geo.groupby(['label','prop'],sort=False)[['A','B25','F']].mean().reset_index(),'feature_summary')
print(geoavg.pivot(index='label',columns='prop',values='A').round(2))
print(geo[geo.group.isin([14,20])][['group','prop','A','B25','F']].round(2))
# Joint sensitivity. Reuse images across every fit, resample intact seed blocks only.
keep=~test.omit_in_unique_sensitivity.values
assert keep.sum()==1788
hits=(predictions('selected')==y)[:,:,keep].reshape(35,-1)
rng=np.random.default_rng(6162026);nboot=10000
blocks=rng.integers(0,5,size=(nboot,5))
minimum=np.full((nboot,35),100.)
for k in range(36):
    z=hits[:,g[keep]==k];n=z.shape[1]
    mult=rng.multinomial(n,np.full(n,1/n),size=nboot)
    minimum=np.minimum(minimum,(mult.astype(float)@z.T.astype(float))*(100/n))
boot=minimum.reshape(nboot,5,7)[np.arange(nboot)[:,None],blocks].mean(1)
rows=[]
for scheme,cols in schemes.items():
    for key,z in effects(boot,cols).items():
        low,high=np.percentile(z,[2.5,97.5])
        rows.append(dict(scheme=scheme,effect=key,lo=low,hi=high,draws=nboot))
print(save(rows,'statistical_sensitivity').query("scheme=='all5'").round(3))
