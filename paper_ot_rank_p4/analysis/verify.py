"""Verify released vectors, derive WGA directly from predictions and export TeX data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import json, hashlib
from scipy.stats import t
from protocol.merge import tables
base=Path(__file__).resolve().parent
dst=base/'tables'
dst.mkdir(exist_ok=True)
protocol=base/'protocol'
joint=base/'P4ABC_joint'
m=pd.read_csv(joint/'metrics.csv')
for f,v in json.loads((protocol/'bundle.json').read_bytes()).items():
    assert hashlib.sha256((protocol/f).read_bytes()).hexdigest()==v
for name in ['nico','wb']:
    x=np.load(protocol/(name+'.npz'))
    p=x['A']
    print(name,'ESS',1/(p@p),'distinct',sum(-np.expm1(len(p)*np.log1p(-p))))
    for g in np.unique(x['g']):
        ix=np.flatnonzero(x['g']==g)
        order=ix[np.lexsort((x['ids'][ix],p[ix]))]
        np.testing.assert_array_equal(x['F'][order],p[order[::-1]])
        for seed in range(41001,41006):
            np.testing.assert_array_equal(np.sort(x['B'+str(seed)][ix]),p[order])
pred=np.load(joint/'predictions.npz')
assert m.job.nunique()==60 and len(m)==210
for b,src in [('P4A','active'),('P4B','active'),('P4C','wb')]:
    test=pd.read_csv(protocol/(src+'.csv')).query('split_name=="test"')
    for row in m[m.block==b].itertuples():
        mask=np.ones(len(test),dtype=bool) if row.test=='primary' else ~test.omit_in_unique_sensitivity.values
        g=test.group_id.values[mask]
        ok=(pred[row.job+'_'+row.stage]==test.y.values)[mask]
        acc=100*np.bincount(g,weights=ok)/np.bincount(g)
        np.testing.assert_allclose(acc,json.loads(row.acc))
        np.testing.assert_allclose([min(acc),np.mean(np.sort(acc)[:4]),100*ok.mean()],[row.wga,row.worst4,row.avg])
with TemporaryDirectory() as td:
    tables(m,Path(td))
    for k in ['contrasts.csv','turnover.csv']:
        pd.testing.assert_frame_equal(pd.read_csv(Path(td)/k),pd.read_csv(joint/k),atol=1e-10,rtol=1e-10)
p2=pd.read_csv(base/'historical/waterbirds/results/metrics_per_seed.csv')
p2['block']='WB'
p2['stage']=p2.stage.map({'best':'selected','last':'e100'})
full=pd.concat([m[m.test=='primary'],p2],ignore_index=True)
labels=[('P4A','CE','NICO++ ResNet CE'),('P4A','FastDRO','NICO++ ResNet Fast-DRO'),('P4B','CE','NICO++ ConvNeXt CE'),('WB','CE','Waterbirds .43 CE'),('WB','FastDRO','Waterbirds .43 Fast-DRO'),('P4C','CE','Waterbirds .70 CE')]
def tex(v):
    return ' & '.join('$%.2f$'%k for k in v)+r'\\'
rows=[]
final=[]
for b,loss,title in labels:
    for check in ['selected','e100']:
        f=full.query('block==@b and loss==@loss and stage==@check').pivot(index='seed',columns='arm',values='wga')
        f['R']=f.B-f.F
        f['G']=f.A-f.B
        f['D']=f.R-f.G
        if check=='selected':
            if rows: rows.append(r'\midrule')
            rows.append(r'\multicolumn{7}{@{}l}{\emph{'+title+r'}}\\')
            rows.extend(str(i)+' & '+tex(v) for i,v in f.iterrows())
            for var in ['R','G','D']:
                mu=f[var].mean()
                half=t.ppf(.975,4)*f[var].std()/np.sqrt(5)
                print(title,var,'%.2f [%.2f,%.2f]'%(mu,mu-half,mu+half))
        else:final.append(title+' & '+tex(f.mean()))
for file,lines in [('seeds',rows),('final',final)]:
    (dst/(file+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8')
print('Verified WGA, Worst-4, overall accuracy, group accuracies, contrasts and turnover.')
