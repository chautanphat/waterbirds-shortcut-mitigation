"""Release holdout summaries after verifying both part locks."""
from worker import *
import io
from kaggle_inputs import input_files
from scipy.stats import t
def contrasts(x):
    def pair(loss,a,b):
        j=lambda arm:[loss+'_'+arm+'_'+str(seed) for seed in range(41001,41006)]
        return x.loc[j(a)].values-x.loc[j(b)].values
    out={}
    for name,a,b in [('R','B','F'),('G','A','B'),('A-F','A','F')]:
        for loss in ['CE','FastDRO']:out[name+'_'+loss]=pair(loss,a,b)
        out['I_'+name]=out[name+'_FastDRO']-out[name+'_CE']
    return out
def analyse(out,te,predictions):
    allmetrics=[];groups=[];summary=[];boots=[]
    for stage in ['best','last']:
        m=[]
        for r in jobs.itertuples():
            pred=predictions[r.job_id+'_'+stage]
            assert pred.shape==(len(te),) and np.isin(pred,np.arange(2)).all()
            s=metrics(te,pred)
            a=np.array(s.pop('groups'))
            m.append(pred==te.y.values)
            for k,val in enumerate(a):
                groups.append(dict(job=r.job_id,stage=stage,group=k,n=int((te.group_id==k).sum()),accuracy=val,minimum=val==a.min()))
            allmetrics.append(dict(job=r.job_id,stage=stage,seed=r.seed,arm=r.arm,loss=r.loss,
                   macro=a.mean(),**s))
        frame=pd.DataFrame(allmetrics).query('stage==@stage').set_index('job')
        for metric in ['wga','macro','avg']:
            for name,x in contrasts(frame[metric]).items():
                sd=x.std(ddof=1);hw=t.ppf(.975,4)*sd/np.sqrt(5)
                summary.append(dict(stage=stage,metric=metric,contrast=name,primary=stage=='best' and metric=='wga' and name=='R_CE',
                    mean=x.mean(),sd=sd,lo=x.mean()-hw,hi=x.mean()+hw,pos=int((x>0).sum()),tie=int((x==0).sum()),neg=int((x<0).sum()),
                    **{'s'+str(i+41001):v for i,v in enumerate(x)}))
        if stage!='best':continue
        rng=np.random.default_rng(20261215)
        arr=np.array(m,dtype=np.uint8)
        wga=np.full((30,10000),100.)
        for k in range(4):
            idx=np.flatnonzero(te.group_id.values==k)
            idx=idx[np.argsort(te.img_id.values[idx])]
            for start in range(0,10000,100):
                pick=idx[rng.integers(0,len(idx),size=(100,len(idx)))]
                wga[:,start:start+100]=np.minimum(wga[:,start:start+100],arr[:,pick].mean(axis=2)*100)
        for name,x in contrasts(pd.DataFrame(wga,index=jobs.job_id)).items():
            lo,hi=np.percentile(x.mean(axis=0),[2.5,97.5])
            boots.append(dict(contrast=name,lo=lo,hi=hi))
    for name,rows in [('metrics_per_seed',allmetrics),('group_metrics',groups),('contrasts',summary),('bootstrap_summary',boots)]:
        pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    primary=next(x for x in summary if x['primary'])
    print('Primary CE B-F, points, seed interval:',primary['mean'],primary['lo'],primary['hi'])
    print('Fixed-model image interval:',boots[0])
def combine():
    _,va,te=validate()
    out=W/'WB_P2_joint';out.mkdir(exist_ok=True)
    sources={};checks=[];predictions={}
    for part in (1,2):
        name='Waterbirds_P2_part'+str(part)+'_results.zip'
        paths=[file for kind,file in input_files(I, name, set()) if kind == 'probe']+list(W.glob(name))
        if len(set(sha256_file(p) for p in paths))!=1:raise RuntimeError('Attach exactly one version of '+name)
        sources[part]=paths[0]
        with zipfile.ZipFile(paths[0]) as z:
            assert len(set(z.namelist()))==len(z.namelist()) and z.testzip() is None
            for fn,h in json.loads(z.read('hashes.json')).items():assert digest(z.read(fn))==h
            lock=json.loads(z.read('run_lock.json'))
            rec=json.loads(z.read('checkpoint_lock.json'))
            subset=jobs[jobs.part==part]
            assert lock['part']==part and lock['bundle']==sha256_file(D/'bundle.json')
            assert lock['images']==cfg['images_sha256'] and lock['jobs']==subset.job_id.tolist()
            assert set(rec)==set(lock['jobs'])
            for r in subset.itertuples():
                entry=rec[r.job_id]
                history=z.read(r.job_id+'/history.json')
                assert digest(history)==entry['files']['history.json'] and entry['identity']==marker(r)
                hist=json.loads(history)
                assert len(hist)==100 and [h['epoch'] for h in hist]==list(range(100))
                for h in hist:
                    calc=metrics(va,np.asarray(h['pred']))
                    assert calc['avg']==h['avg'] and calc['wga']==h['wga'] and calc['groups']==h['groups']
                e=best(hist)
                assert entry['epoch']==e
                checks.append(dict(job=r.job_id,epoch=e,ties=sum(h['wga']==hist[e]['wga'] for h in hist),
                            ties_both=sum(h['wga']==hist[e]['wga'] and h['avg']==hist[e]['avg'] for h in hist),
                            seconds=entry['seconds'],resumed=entry['resumed_at'],skips=sum(h['skipped'] for h in hist)))
    assert len(checks)==30
    put(out/'joint_lock.json',{str(k):sha256_file(v) for k,v in sources.items()})
    pd.DataFrame(checks).to_csv(out/'checkpoint_audit.csv',index=False)
    for path in sources.values():
        with zipfile.ZipFile(path) as z, np.load(io.BytesIO(z.read('holdout.npz')),allow_pickle=False) as f:
            assert np.array_equal(te.img_id,f['ids'])
            for k in f.files:
                if k=='ids':continue
                assert k not in predictions
                predictions[k]=f[k]
    assert set(predictions) == {job+'_'+stage for job in jobs.job_id for stage in ('best','last')}
    analyse(out,te,predictions)
    te[['img_id','group_id','y']].to_csv(out/'test_order.csv',index=False)
    np.savez(out/'predictions.npz',**predictions)
    shutil.make_archive(str(W/'Waterbirds_P2_joint_results'),'zip',out)
    print(W/'Waterbirds_P2_joint_results.zip')

