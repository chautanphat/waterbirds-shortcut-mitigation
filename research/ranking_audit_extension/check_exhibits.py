"""Check the actual LaTeX table cells against the regenerated CSVs."""
from pathlib import Path
import os, re
import pandas as pd
import numpy as np
from zipfile import ZipFile
from io import BytesIO
base=Path(__file__).resolve().parent
root=base.parents[1]
out=Path(os.environ.get("P0_OUTPUT",str(base/"p0_evidence")))
paper=root/"paper_ot_rank"
tex=(paper/'main.tex').read_text(encoding='utf8')
with ZipFile(paper/'Who_Gets_the_Weight_Overleaf.zip') as f:
    assert f.read('main.tex').replace(b'\r\n',b'\n')==tex.encode()
    for item in f.namelist():
        assert f.read(item)==(paper/item).read_bytes()
tables=re.findall(r'\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}',tex,flags=re.S)
assert len(tables)==5
def csv(n): return pd.read_csv(out/(n+'.csv'))
runs=csv('runs'); sm=csv('sampler'); temp=csv('temperature'); split=csv('splits'); con=csv('contrasts')
datasets=['Spawrious','NICO_B2'];losses=['CE','FastDRO'];arms=['F','Neg','B','Pos','A']
lines=[[l.strip().split('&') for l in s.splitlines() if '&' in l][1:] for s in tables]
assert list(map(len,lines))==[4,9,12,4,10]
checks=[]
def check(tab,row,skip,expected,prec):
    raw=' '.join(lines[tab-1][row][skip:]).replace('1,600','1600').replace('1,800','1800').replace('2,000','2000').replace('5,400','5400').replace('1,238','1238').replace('1,000','1000').replace('2,289','2289')
    nums=[float(v) for v in re.findall(r'-?\d+(?:\.\d+)?',raw)]
    assert len(nums)==len(expected),(tab,row,raw,nums,expected)
    for j,(a,b) in enumerate(zip(nums,expected)):
        n=prec if type(prec)==int else prec[j]
        assert abs(a-b)<=.5*10**(-n)+1e-9,(tab,row,j,a,b)
        checks.append(dict(table=tab,row=row+1,numeric_position=j+1,printed=a,recomputed=b,decimals=n))
def contrast(d,m,x,l,sp='test'):
    t=con[(con.dataset==d)&(con.metric==m)&(con.contrast==x)&(con.loss==l)&(con.split==sp)]
    assert len(t)==1
    return t[['mean','lo','hi']].iloc[0].tolist()
def nsplit(d,s):
    return int(split[(split.dataset==d)&(split.split==s)].n.item())
for i,d in enumerate(datasets):
    sub=sm[sm.dataset==d].groupby('arm')[['rho','tv']].mean().loc[arms]
    for j in range(2):check(1,2*i+j,2,sub.iloc[:,j],3)
    for j,L in enumerate(losses):
        r=runs[(runs.dataset==d)&(runs.loss==L)]
        m=r.groupby('arm')[['test_wga','worst4','overall']].mean().loc[arms]
        for k in range(3):
            ri=(2*i+j)*3+k
            check(3,ri,2,m.iloc[:,k],1 if k==0 else 2)
            assert ['textbf' in s for s in lines[2][ri][2:]]==list(m.iloc[:,k]==m.iloc[:,k].max())
        check(4,2*i+j,2,contrast(d,'WGA','B-F',L)+contrast(d,'WGA','A-B',L),[1,2,2]*2)
    for j,m in enumerate(['WGA','Worst4','overall']+(['omit_dachshund','WGA'] if i==0 else ['omit_airways','omit_landways'])):
        sp='validation_audit' if i==0 and j==4 else 'test'
        m='Overall' if m=='overall' else m
        check(5,5*i+j,2,[contrast(d,m,'B-F',l,sp)[0] for l in losses]+contrast(d,m,'B-F','interaction',sp),2)
sp,nico=datasets
arr=[np.load(paper/'analysis'/(d+'.npz')) for d in datasets]
check(2,0,1,[len(set(a[k])) for a in arr for k in ['classes','context']],0)
check(2,1,1,[nsplit(d,'train') for d in datasets],0)
with ZipFile(root/'revision_ot_diagnostics/incoming_zips/NICO_B2_P1_CE_results.zip') as z:
    mf=pd.read_csv(BytesIO(z.read('bundle/b2_manifest.csv')))
s=pd.read_csv(root/'revision_ot_diagnostics/evidence/spawrious_cpu/manifest.csv')
check(2,2,1,[s.query("split=='train'").conflict.sum(),len(mf.query("split_name=='train' and role=='C'"))],0)
check(2,3,1,[nsplit(d,'used_reference') for d in datasets],0)
check(2,4,1,[nsplit(sp,'checkpoint'),nsplit(nico,'val_select')],0)
assert '---' in lines[1][5][2] and 'validation_audit' not in arr[1].files
check(2,5,1,[nsplit(sp,'validation_audit')],0)
check(2,6,1,[v for d,a in zip(datasets,arr) for v in [nsplit(d,'test'),a['test'].shape[-1]]],0)
check(2,7,1,temp.ESS,2);check(2,8,1,temp.coverage,2)
sw=csv('switch')
np.testing.assert_allclose(sw.gap_to_new_minimum,[18,8,2,12,16])
np.testing.assert_allclose(sw.old_group_gain-sw.gap_to_new_minimum,sw.WGA_change)
np.testing.assert_allclose(sw.mean().values[-3:],[6.4,11.2,-4.8])
assert '18, 8, 2, 12 and 16' in tex
for d,pair in zip(datasets,[[-9.2,-1.8],[-15.2,.4]]):
    row=csv('test_resampling').query("dataset==@d and loss=='interaction'").iloc[0]
    np.testing.assert_allclose([row.lo,row.hi],pair)
    assert ('['+str(pair[0])+','+str(pair[1])+']') in tex
pd.DataFrame(checks).to_csv(out/'tex_cells.csv',index=False)
print('Matched values:',len(checks),'plus Equation 9, bootstrap and Table 3 bolding')

