"""All 15 fits required. Recompute both endpoints directly from stored predictions."""
from experiment import *
def estimates(p):
    rows=[]
    for (end,metric),frame in p.groupby(['endpoint','metric'],sort=False):
        for j in ('A','B','F','R','G','D','A_minus_F'):
            values=frame[j].to_numpy()
            check(len(values)==5 and np.isfinite(values).all(),'incomplete pairs')
            mu=values.mean()
            sd=values.std(ddof=1)
            err=2.7764451051977987*sd/np.sqrt(5)
            rows.append(dict(endpoint=end,metric=metric,term=j,n=5,mean=mu,sd=sd,lo95=mu-err,hi95=mu+err,positive=int((values>0).sum())))
    return pd.DataFrame(rows)
def contrasts(frame):
    rows=[]
    for (end,seed),s in frame.groupby(['endpoint','seed'],sort=False):
        for metric in ('wga','group_macro','accuracy','g0','g1','g2','g3'):
            a,b,f=s.set_index('arm').loc[list('ABF'),metric]
            rows.append(dict(endpoint=end,seed=seed,metric=metric,A=a,B=b,F=f,R=b-f,G=a-b,D=(b-f)-(a-b),A_minus_F=a-f))
    return pd.DataFrame(rows)
def summarize():
    tr,va,te,ref=splits()
    vec=get_vectors()
    rows=[]
    valrows=[]
    preds=te[['img_id','y','g']].copy()
    for job in JOBS:
        data=json.loads(result(job).read_bytes())
        valid_result(data,job)
        arm,s=job.split('_')
        w=vector(vec,job)
        check(data['weight_hash']==sha(w.tobytes()),'assignment mismatch')
        for h in data['hist']:
            z=score(h['correct'],va)
            valrows.append(dict(job=job,epoch=h['epoch'],loss=h['loss'],seconds=h['seconds'],draws=h['draws'],val_wga=z.min(),**{'val_g'+str(i):float(u) for i,u in enumerate(z)}))
        for ep in ('selected','epoch300'):
            e=data['best_epoch'] if ep=='selected' else 300
            pred=data[ep]['test']
            preds[job+'_'+ep]=pred
            c=counts(pred,te)
            z=score(c,te)
            rows.append(dict(endpoint=ep,seed=int(s),arm=arm,epoch=e,val_wga=score(data['hist'][e-1]['correct'],va).min(),wga=z.min(),group_macro=z.mean(),accuracy=100*sum(c)/len(te),**{'g'+str(i):float(u) for i,u in enumerate(z)}))
    runs=pd.DataFrame(rows)
    pairs=contrasts(runs)
    stats=estimates(pairs)
    print(stats[stats.metric=='wga'].round(3).to_string(index=False))
    files=[]
    for name,frame in [('runs',runs),('paired',pairs),('summary',stats),('test_predictions',preds),('validation',pd.DataFrame(valrows))]:
        path=W/(name+'.csv')
        frame.to_csv(path,index=False)
        files.append(path)
    return files
