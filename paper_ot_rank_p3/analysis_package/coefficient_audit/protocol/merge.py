"""Paired analysis after all four complete part archives pass validation."""
from worker import *
import io
from scipy.stats import t
from kaggle_inputs import input_files

def verify_parts():
    tr,va,te=validate()
    sources={}
    audits=[]
    for part in (1,2,3,4):
        name=f'NICO_P3x4_part{part}_results.zip'
        src=[p for kind,p in input_files(I,name,set()) if kind=='probe']+list(W.glob(name))
        if len(set(sha256_file(p) for p in src))!=1:
            raise RuntimeError('Attach one unambiguous copy of '+name+' and all other parts from the same four-part release.')
        sources[part]=src[0]
        with zipfile.ZipFile(src[0]) as z:
            assert z.testzip() is None and len(set(z.namelist()))==len(z.namelist())
            hashes=json.loads(z.read('hashes.json'))
            for f,h in hashes.items():assert digest(z.read(f))==h,f
            lock=json.loads(z.read('run_lock.json'))
            chk=json.loads(z.read('checkpoint_lock.json'))
            rows=jobs[jobs.part==part]
            assert lock['part']==part and lock['jobs']==rows.job_id.tolist() and lock['images']==cfg['images_sha256']
            assert lock['bundle']==sha256_file(D/'bundle.json') and lock['protocol']==cfg
            assert set(chk)==set(rows.job_id)
            assert all(k in hashes for k in ('run_lock.json','checkpoint_lock.json','holdout.npz'))
            for r in rows.itertuples():
                job=r.job_id
                rec=chk[job]
                assert rec['identity']==marker(r)
                for file in ['history.json','trace.npz']:
                    assert hashes[job+'/'+file]==rec['files'][file]
                hist=json.loads(z.read(job+'/history.json'))
                assert [h['epoch'] for h in hist]==list(range(100))
                for h in hist:
                    pred=np.asarray(h['pred'])
                    assert np.isin(pred,np.arange(6)).all()
                    assert all(h[k]==v for k,v in metrics(va,pred).items())
                assert best(hist)==rec['epoch']
                audits.append(dict(job=job,selected_epoch=best(hist)+1,skips=sum(h['skipped'] for h in hist),
                    seconds=rec['seconds'],resumed=rec['resumed_at']))
    assert len(audits)==20
    return tr,te,sources,pd.DataFrame(audits)

def analyse_trace(row,z,tr,selected,out):
    job=row.job_id
    history=json.loads(z.read(job+'/history.json'))
    with np.load(io.BytesIO(z.read(job+'/trace.npz')),allow_pickle=False) as raw:
        idx=raw['idx'].astype(np.int64)
        v=raw['v'].astype(float)
        losses=raw['loss'].astype(float)
        skips=raw['skip']
    check_trace(idx,v,losses,skips,row.loss,history)
    # The generating host checked every draw against the seeded sampler before sealing.
    block=np.repeat(np.arange(43),[128]*42+[24])
    b=np.bincount(block)[block]
    ok=~skips[:,block]
    q=quantiles()
    band=np.minimum((q*5).astype(int)+1,5)
    g=tr.group_id.to_numpy()
    n=len(tr)
    per_image=[]; strata=[]; summary=[]
    for tag,end in [('selected',selected),('e025',25),('e050',50),('e075',75),('e100',100)]:
        valid=ok[:end]
        steps=int((~skips[:end]).sum())
        ix=idx[:end][valid]
        coeff=v[:end][valid]
        sizes=np.broadcast_to(b,valid.shape)[valid]
        def accum(w=None):return np.bincount(ix,weights=w,minlength=n)
        counts=accum()
        c=accum(coeff)
        ce=accum(1/sizes)
        u=100*(c-ce)/steps
        assert abs(c.sum()/steps-1)<2e-5 and abs(u.sum())<.002
        if row.loss=='CE':assert np.max(abs(u))<1e-5
        def avg(w):return np.divide(accum(w),counts,out=np.full(n,np.nan),where=counts>0)
        fields=dict(job=job,stage=tag,completed=end,steps=steps)
        tab=pd.DataFrame(dict(**fields,img_id=tr.img_id,group=g,rank_q=q,band=band,
            p=dist(row),D=counts,C=c,C_per_step=c/steps,M=avg(coeff*sizes),
            mean_loss=avg(losses[:end][valid]),uniform_C=ce,U_pp=u))
        per_image.append(tab)
        by=tab.groupby(['group','band']).agg(images=('D','size'),unseen=('D',lambda x:(x==0).sum()),
            draws=('D','sum'),C_per_step=('C_per_step','sum'),U_pp=('U_pp','sum'),mean_M_sampled=('M','mean')).reset_index()
        strata.append(by.assign(**fields))
        top=q>=.8
        summary.append(dict(**fields,loss=row.loss,arm=row.arm,seed=row.seed,skips=int(skips[:end].sum()),
            Q5_draws=counts[top].sum(),Q5_uniform_pp=100*ce[top].sum()/steps,
            Q5_coeff_pp=100*c[top].sum()/steps,U=u[top].sum(),unseen=int((counts==0).sum())))
    pd.concat(per_image).to_csv(out/(job+'_images.csv.gz'),index=False,compression='gzip')
    return summary,pd.concat(strata)

def paired(values):
    vals=np.array(values,dtype=float)
    assert len(vals)==5 and np.isfinite(vals).all()
    avg=vals.mean()
    half=t.ppf(.975,4)*vals.std(ddof=1)/np.sqrt(5)
    return dict(mean=avg,lo=avg-half,hi=avg+half,**{f's{seed}':x for seed,x in zip(cfg['seeds'],vals)})

def combine():
    tr,te,src,audit=verify_parts()
    out=W/'P3x4_joint'
    out.mkdir(exist_ok=True,parents=True)
    put(out/'joint_lock.json',{str(k):sha256_file(v) for k,v in src.items()})
    audit.to_csv(out/'checkpoint_audit.csv',index=False)
    selected=audit.set_index('job').selected_epoch.to_dict()
    summary=[]; strata=[]; preds={}
    for part,path in src.items():
        with zipfile.ZipFile(path) as z:
            for row in jobs[jobs.part==part].itertuples():
                records,groups=analyse_trace(row,z,tr,selected[row.job_id],out)
                summary+=records;strata.append(groups)
            with np.load(io.BytesIO(z.read('holdout.npz')),allow_pickle=False) as f:
                assert np.array_equal(f['ids'],te.img_id)
                assert set(f.files)=={'ids'}|{job+'_'+tag for job in jobs[jobs.part==part].job_id for tag in ['selected',*STAGES]}
                for k in f.files:
                    if k=='ids':continue
                    assert k not in preds and np.isin(f[k],np.arange(6)).all()
                    preds[k]=f[k]
    assert len(preds)==len(summary)==100
    for m in summary:
        s=metrics(te,preds[m['job']+'_'+m['stage']])
        m.update(wga=s['wga'],avg=s['avg'],worst4=np.mean(sorted(s['groups'])[:4]))
    frame=pd.DataFrame(summary)
    frame.to_csv(out/'per_fit.csv',index=False)
    pd.concat(strata).to_csv(out/'by_group_quintile.csv',index=False)
    contrasts=[]
    for stage,rows in frame.groupby('stage'):
        tab=rows.set_index(['loss','arm','seed']).sort_index()
        def a(loss,arm,col):return tab.loc[(loss,arm),col].reindex(cfg['seeds']).values
        uB=a('FastDRO','B','U');uF=a('FastDRO','F','U')
        gap=lambda loss:a(loss,'B','wga')-a(loss,'F','wga')
        for name,x in [('U_F',uF),('U_B',uB),('U_F_minus_B',uF-uB),('R_CE',gap('CE')),
                       ('R_FastDRO',gap('FastDRO')),('I_R',gap('FastDRO')-gap('CE'))]:
            contrasts.append(dict(stage=stage,contrast=name,**paired(x)))
    contrasts=pd.DataFrame(contrasts)
    contrasts.to_csv(out/'contrasts.csv',index=False)
    np.savez_compressed(out/'holdout.npz',ids=te.img_id.to_numpy(),**preds)
    te[['img_id','group_id','y']].to_csv(out/'test_order.csv',index=False)
    result=shutil.make_archive(str(W/'NICO_P3x4_joint_results'),'zip',out)
    print(contrasts.query("stage=='e100'")[['contrast','mean','lo','hi']].round(3).to_string(index=False))
    print(result)
