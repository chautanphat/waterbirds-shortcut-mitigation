"""Paired Waterbirds comparison. Python 3 + NumPy, pandas, SciPy. Runs on CPU."""
from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.stats import t
base=Path(__file__).resolve().parent
p=base/'P2_CE'
j=base/'P4ABC_joint'
d=base/'protocol'
df=pd.read_csv(d/'wb.csv')
pd.testing.assert_frame_equal(df,pd.read_csv(p/'manifest.csv'))
te=df[df.split_name=='test'].reset_index(drop=True)
pd.testing.assert_frame_equal(te[['img_id','group_id','y']],pd.read_csv(p/'test_order.csv')[['img_id','group_id','y']])
pre=np.load(p/'assignments.npz');new=np.load(d/'wb.npz')
for k in ['g','ids']:np.testing.assert_array_equal(pre[k],new[k])
g=pre['g']
E=1/(.25/np.bincount(g//2)).sum()
s=json.loads((d/'protocol.json').read_bytes())['s']
u=(np.bincount(g,weights=pre['A'])/np.bincount(g))[g]
seeds=range(41001,41006)
rows=[]
for k in ['A','F',*['B'+str(i) for i in seeds]]:
    a=pre[k];b=new[k]
    np.testing.assert_allclose(b,u+s*(a-u),atol=1e-14,rtol=0)
    np.testing.assert_allclose(np.bincount(g,weights=a),np.bincount(g,weights=b),atol=1e-12,rtol=0)
    for z,tgt in [(pre,.43),(new,.70)]:
        x=z[k]
        assert np.isclose(1/(x@x)/E,tgt)
        rows.append([tgt,k,1/(x@x),abs(x-z['A']).sum()/2,abs(x-z['F']).sum()/2,-np.expm1(len(x)*np.log1p(-x)).sum(),*np.bincount(g,weights=x)])
pd.DataFrame(rows,columns=['ess_ratio','arm','ess','tv_A','tv_F','expected_distinct','m0','m1','m2','m3']).to_csv(base/'sampling.csv',index=False)
oldpred=np.load(p/'predictions.npz')
newpred=np.load(j/'predictions.npz')
np.testing.assert_array_equal(newpred['ids_4'],te.img_id)
oldmet=pd.read_csv(p/'metrics_per_seed.csv').set_index(['job','stage'])
newmet=pd.read_csv(j/'metrics.csv').query("block=='P4C'").set_index(['job','stage'])
def values(w):
    a,b,f=[w[...,i] for i in range(3)]
    return {'A':a,'B':b,'F':f,'R':b-f,'G':a-b,'D':2*b-a-f,'A-F':a-f}
records=[];gr=[]
for stage,st in [('selected','best'),('e100','last')]:
    jobs=[f'CE_{arm}_{seed}' for seed in seeds for arm in 'ABF']
    hit=np.column_stack([oldpred[x+'_'+st]==te.y.to_numpy() for x in jobs]+[newpred['P4C_'+x+'_'+stage]==te.y.to_numpy() for x in jobs])
    rng=np.random.default_rng(20261215)
    points=[];boots=np.ones((10000,30))
    for group in range(4):
        x=hit[te.group_id==group]
        points.append(x.mean(0))
        # Multinomial over unique vectors of paired predictions, equivalent to drawing the same image indices across models.
        v,c=np.unique(x,axis=0,return_counts=True)
        n=len(x)
        for ii in range(0,10000,500):
            counts=rng.multinomial(n,c/n,size=500)
            boots[ii:ii+500]=np.minimum(boots[ii:ii+500],counts.astype(float)@v.astype(float)/n)
    points=np.asarray(points)*100
    w=points.min(0).reshape(2,5,3)
    np.testing.assert_allclose(w.flatten(),[oldmet.loc[(x,st),'wga'] for x in jobs]+[newmet.loc[('P4C_'+x,stage),'wga'] for x in jobs])
    for gi,a in enumerate(points):
        for i,level in enumerate([.43,.70]):
            aa,bb,ff=a.reshape(2,5,3)[i].mean(0)
            gr.append([stage,level,gi,aa,bb,ff,bb-ff,aa-bb])
    boots=100*boots.reshape(-1,2,5,3)
    for name,point,boot in [('0.43',w[0],boots[:,0]),('0.70',w[1],boots[:,1]),('0.70 minus 0.43',w[1]-w[0],boots[:,1]-boots[:,0])]:
        b=values(boot)
        for k,x in values(point).items():
            val=x.mean()
            err=t.ppf(.975,4)*x.std(ddof=1)/np.sqrt(5)
            lo,hi=np.percentile(b[k].mean(1),[2.5,97.5])
            records.append([stage,name,k,val,val-err,val+err,lo,hi,*x])
tbl=pd.DataFrame(records,columns=['stage','ESS_ratio','effect','mean','seed_lo','seed_hi','image_lo','image_hi',*seeds])
tbl.to_csv(base/'Waterbirds_paired.csv',index=False)
pd.DataFrame(gr,columns=['stage','ESS_ratio','group','A','B','F','R','G']).to_csv(base/'Waterbirds_groups.csv',index=False)
print(tbl.query("stage=='selected' or ESS_ratio=='0.70 minus 0.43'").round(3).to_string(index=False))