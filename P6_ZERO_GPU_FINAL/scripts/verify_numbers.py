"""Check all settings and shuffle summaries plus named legacy discrepancies."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t
base=Path(__file__).resolve().parents[1]
src=base/'inputs'
r=base/'results'
status={}
def check(key,actual,expected):
    x=np.asarray(actual,dtype=float)
    np.testing.assert_allclose(x.round(2),expected,rtol=0,atol=1e-8,err_msg=key)
    status[key]=x.tolist()
for fn,field in [('all_settings','setting'),('shuffle_effects','scheme')]:
    data=pd.read_csv(r/f'p6_{fn}.csv')
    for (stage,setting),df in data.groupby(['stage',field]):
        rows=df.set_index('effect')
        a,b,f=rows.loc[list('ABF'),[str(i) for i in range(41001,41006)]].values
        for k,x in dict(A=a,B=b,F=f,R=b-f,G=a-b,D=2*b-f-a,AF=a-f).items():
            np.testing.assert_allclose(x,rows.loc[k,[str(i) for i in range(41001,41006)]].to_numpy(float),atol=1e-9)
            m=x.mean()
            h=t.ppf(.975,4)*x.std(ddof=1)/np.sqrt(5)
            np.testing.assert_allclose([m,m-h,m+h],rows.loc[k,['mean','lo','hi']].to_numpy(float),atol=1e-9)
            status[f'{stage}/{setting}/{k}']=[m,m-h,m+h]
    sel=data[data.stage=='selected'].set_index([field,'effect'])
    if field=='setting':
        for k,ex in dict(P4A_CE=[47.60,49.80,36.83,12.97,-2.20,15.18,10.77],
              P4A_FastDRO=[57.72,53.47,45.09,8.38,4.25,4.12,12.63],P4B_CE=[67.05,65.99,60.95,5.04,1.06,3.98,6.11],
              P2_CE=[71.83,61.18,51.14,10.05,10.65,-.60,20.69],P2_FastDRO=[79.51,72.18,66.43,5.75,7.34,-1.59,13.08],
              P4C_CE=[67.56,63.44,57.21,6.23,4.12,2.12,10.35]).items():
            check('headline/'+k,[sel.loc[(k,e),'mean'] for e in ['A','B','F','R','G','D','AF']],ex)
    else:
        for k,ex in dict(historical=[[12.97,7.15,18.79],[-2.20,-8.39,3.99],[15.18,5.34,25.01]],
                       all5=[[12.96,8.76,17.15],[-2.19,-9.01,4.63],[15.15,6.17,24.12]],
                       fresh4=[[12.95,8.74,17.16],[-2.19,-9.45,5.08],[15.14,5.48,24.80]]).items():
            check('shuffle/'+k,[sel.loc[(k,e),['mean','lo','hi']].values for e in 'RGD'],ex)
u=pd.read_csv(src/'initial_wga.csv').query("dataset=='NICO_B2' and loss=='CE'")
check('Historical A minus Pos',(u.A-u.Pos).mean(),-6.80)
q=pd.read_csv(src/'wb.csv').query("stage=='selected' and effect=='G' and ESS_ratio=='0.70 minus 0.43'")
check('S5 archived image interval',q[['image_lo','image_hi']].values[0],[-7.09,-5.03])
q=pd.read_csv(src/'nico_test_overlap.csv').query("mode=='no_cross' and metric=='WGA' and contrast=='A-B' and loss=='CE'")
check('S7 no_cross',q['mean'].item(),-4.42)
q=pd.read_csv(src/'knn_wga.csv').sort_values('seed')
def triple(z):
    rev=z.B_shared-z.F_alt
    gain=z.A_alt-z.B_shared
    return np.array([rev,gain,rev-gain]).T
check('S9 R G D by loss',np.hstack([triple(q[q.loss==loss]) for loss in ('CE','FastDRO')]),
 [[10.20,1.02,9.18,13.10,6,7.10],[5.10,-2,7.10,6.12,2.90,3.22],
  [18.37,-3.06,21.43,6.12,8.16,-2.04],[16.33,4.98,11.35,6.12,10.98,-4.86],[8.16,5.06,3.10,8.16,10.20,-2.04]])
z=pd.read_csv(r/'p6_class_level_effects.csv').query("stage=='selected' and scheme=='all5'")
check('macro by classes',z['mean'].mean(),-.31)
check('A-B by class',z['mean'],[5.18,7.19,-4.33,-13.73,.85,2.96])
q=pd.read_csv(r/'p6_context_level_effects.csv').query("stage=='selected' and scheme=='fresh4' and label=='Airways'")
assert len(q)==6 and (q['mean']<0).all()
check('Airways four fresh shuffles',q['mean'].mean(),-13.62)
(r/'p6_numerical_audit.json').write_text(json.dumps(dict(passed=True,values=status),indent=2))
print('Verified',len(status),'summaries')
