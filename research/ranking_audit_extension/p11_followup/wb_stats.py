"""P11 report from per-image predictions. Partial seed blocks never enter estimates."""
import json,hashlib,zipfile,io
import pandas as pd,numpy as np
from scipy.stats import t
from pathlib import Path
sha=lambda b:hashlib.sha256(b).hexdigest()
def summarize(records,va,te,folder,with_k=False):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    arms='ABFK' if with_k else 'ABF'
    seeds=[i for i in range(81001,81006) if all(f'{c}_{i}' in records for c in arms)]
    if with_k and len(seeds)!=5:raise ValueError('Need five complete A/B/F/K blocks')
    if seeds not in [list(range(81001,81005)),list(range(81001,81006))]:raise ValueError('Unexpected ABF blocks')
    rows=[];val=[];preds=te[['img_id','y','g']].copy()
    nv=np.bincount(va.g);nt=np.bincount(te.g)
    def counts(p,frame):
        p=np.array(p)
        assert p.shape==(len(frame),) and np.isin(p,[0,1]).all()
        return np.bincount(frame.g,weights=p==frame.y.to_numpy()).astype(int)
    for s in seeds:
        for c in arms:
            j=f'{c}_{s}';r=records[j]
            assert r['job']==j and [h['epoch'] for h in r['hist']]==list(range(1,301))
            a=np.array([h['correct'] for h in r['hist']])
            assert a.shape==(300,4) and (a>=0).all() and (a<=nv).all()
            best=int((a/nv).min(1).argmax()+1)
            assert best==r['best_epoch']
            for h in r['hist']:
                val.append(dict(job=j,epoch=h['epoch'],val_wga=min(np.array(h['correct'])/nv)*100,seconds=h['seconds'],draws=h['draws']))
            for end,e in [('selected',best),('epoch300',300)]:
                assert np.array_equal(counts(r[end]['val'],va),a[e-1])
                p=r[end]['test'];preds[j+'_'+end]=p
                cnt=counts(p,te);g=cnt/nt*100
                rows.append(dict(seed=s,arm=c,endpoint=end,epoch=e,wga=g.min(),macro=g.mean(),accuracy=100*cnt.sum()/nt.sum(),**{f'g{i}':v for i,v in enumerate(g)},**{f'n{i}':n for i,n in enumerate(nt)},**{f'hit{i}':n for i,n in enumerate(cnt)}))
    runs=pd.DataFrame(rows);pairs=[];stats=[]
    for end,fr in runs.groupby('endpoint'):
        for metric in ['wga','macro','accuracy','g0','g1','g2','g3']:
            v=fr.pivot(index='seed',columns='arm',values=metric)[list(arms)].copy()
            v['G']=v.A-v.B;v['R']=v.B-v.F;v['D']=v.R-v.G;v['AF']=v.A-v.F
            np.testing.assert_allclose(v.AF,v.G+v.R,atol=1e-12)
            np.testing.assert_allclose(v.D,2*v.B-v.A-v.F,atol=1e-12)
            if with_k:
                v['AK']=v.A-v.K;v['KB']=v.K-v.B
                np.testing.assert_allclose(v.G,v.AK+v.KB,atol=1e-12)
            for seed,row in v.iterrows():pairs.append(dict(endpoint=end,metric=metric,seed=seed,**row.to_dict()))
            for term,x in v.items():
                n=len(x);m=x.mean();margin=t.ppf(.975,n-1)*x.sem()
                stats.append(dict(endpoint=end,metric=metric,term=term,n=n,mean=m,sd=x.std(),lo=m-margin,hi=m+margin,low=x.min(),high=x.max()))
    pairs=pd.DataFrame(pairs);stats=pd.DataFrame(stats)
    if with_k:
        cols=['A','K','B','F','AK','KB','G']
        for end in ['selected','epoch300']:
            block=pairs.query("endpoint==@end and metric=='wga'").set_index('seed')[cols]
            ci=stats.query("endpoint==@end and metric=='wga'").set_index('term')
            assert len(block)==5 and list(block.index)==seeds
            shown=block.copy()
            shown.loc['Mean']=block.mean()
            for key,name in [('lo','95% CI lower'),('hi','95% CI upper')]:
                shown.loc[name]=ci.loc[cols,key]
            shown.columns=['A','K','B','F','A-K','K-B','A-B']
            shown.to_csv(folder/f'table_{end}.csv')
        block=pairs.query("endpoint=='selected' and metric=='wga'").set_index('seed')[cols]
        ci=stats.query("endpoint=='selected' and metric=='wga'").set_index('term')
        lines=[r'\begin{table}[t]\centering\small',
            r'\caption{Waterbirds test WGA (\%) at the earliest maximum validation WGA. Within each group, $K$ gives larger POTER weights to records closer to their five nearest same-class neighbors among 599 conflicting validation references. Differences are in percentage points. The last row gives paired 95\% $t$ intervals across five seeds.}',
            r'\label{tab:wb-knn}',r'\setlength{\tabcolsep}{2.5pt}',
            r'\begin{tabular}{lrrrrrrr}\toprule',r'Seed & $A$ & $K$ & $B$ & $F$ & $A-K$ & $K-B$ & $A-B$\\\midrule']
        block.loc['Mean']=block.mean()
        for s,row in block.iterrows():
            lines.append(str(s)+' & '+' & '.join(f'${val:.2f}$' for val in row)+r'\\')
        lines.extend([r'\midrule 95\% CI & & & & & '+' & '.join(f'$[{ci.loc[c,"lo"]:.2f},{ci.loc[c,"hi"]:.2f}]$' for c in cols[4:])+r'\\',
                      r'\bottomrule\end{tabular}\end{table}'])
        (folder/'table_selected.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
    ix=pairs.set_index(['endpoint','seed','metric']).sort_index()
    gap=pd.concat([ix.xs(m,level='metric')[['G','D']].add_prefix(m+'_') for m in ['wga','macro']],axis=1)
    for c in 'GD':gap['gap_'+c]=gap['wga_'+c]-gap['macro_'+c]
    for key,x in [('runs',runs),('paired',pairs),('summary',stats),('validation',pd.DataFrame(val)),('test_predictions',preds),('decomposition',gap.reset_index())]:
        x.to_csv(folder/(key+'.csv'),index=False)
    print(stats.query("metric=='wga' and endpoint=='selected'").round(3).to_string(index=False))
    return pairs,stats
