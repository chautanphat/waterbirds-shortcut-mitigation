import numpy as np,pandas as pd
from scipy.stats import t
def analyze(D,root,out):
    df=pd.read_csv(D/'active.csv').query("split_name=='test'").reset_index(drop=True)
    old=np.load(D/'P4A.npz');new=np.load(root/'holdout.npz')
    assert np.array_equal(old['ids'],df.img_id) and np.array_equal(new['ids'],df.img_id)
    pairs=[];groups=[];stats=[]
    for stage in ('selected','e100'):
        for s in range(41001,41006):
            a={}
            for c in 'AKBF':
                pred=new[f'K_{s}_{stage}'] if c=='K' else old[f'P4A_CE_{c}_{s}_{stage}']
                assert pred.shape==(1792,) and np.isin(pred,range(6)).all()
                num=np.bincount(df.group_id,weights=pred==df.y.to_numpy());den=np.bincount(df.group_id)
                assert len(den)==36 and min(den)>=48
                acc=100*num/den
                a[c]=acc.min()
                for i in range(36):groups.append(dict(stage=stage,seed=s,arm=c,group=i,n=den[i],correct=num[i],accuracy=acc[i]))
            pairs.append(dict(stage=stage,seed=s,**a,AK=a['A']-a['K'],KB=a['K']-a['B'],AB=a['A']-a['B']))
    p=pd.DataFrame(pairs)
    np.testing.assert_allclose(p.AK+p.KB,p.AB,atol=1e-12)
    np.testing.assert_allclose(p.query("stage=='selected'")[list('ABF')].mean(),[47.60,49.80,36.83],atol=.006)
    for stage,q in p.groupby('stage'):
        for c in ['AK','KB','AB']:
            x=q[c];delta=t.ppf(.975,4)*x.sem()
            stats.append(dict(stage=stage,contrast=c,n=5,mean=x.mean(),low=x.mean()-delta,high=x.mean()+delta))
    for name,frame in [('paired',p),('groups',pd.DataFrame(groups)),('summary',pd.DataFrame(stats))]:frame.to_csv(out/(name+'.csv'),index=False)
    print(p.round(3).to_string(index=False),pd.DataFrame(stats).round(3).to_string(index=False),sep='\n')
