"""CPU-only joint analysis of the three NICO parts. Interim read at author request before Waterbirds."""
import numpy as np,pandas as pd,zipfile,json,io,hashlib
from scipy.stats import t
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def tables(metrics,folder):
    rows=[];turn=[]
    def add(key,label,x):
        vals=np.array(x,dtype=float)
        assert len(vals)==5 and np.isfinite(vals).all()
        m=vals.mean();h=t.ppf(.975,4)*vals.std(ddof=1)/np.sqrt(5)
        rows.append([*key,label,m,m-h,m+h,*vals])
    for (block,ev,stage),d in metrics.groupby(['block','test','stage']):
        for metric in ['wga','avg','worst4']:
            lossvals={}
            for loss,x in d.groupby('loss'):
                frame=x.pivot(index='seed',columns='arm',values=metric).sort_index()
                a,b,f=[frame[k].to_numpy() for k in 'ABF']
                ctr={'R':b-f,'G':a-b,'D':2*b-a-f,'A-F':a-f}
                lossvals[loss]=ctr
                for label,vals in ctr.items():add([block,ev,stage,metric,loss],label,vals)
            if block=='P4A':
                for k in ['R','G','D']:add([block,ev,stage,metric,'DRO-CE'],'I_'+k,lossvals['FastDRO'][k]-lossvals['CE'][k])
        for (loss,seed),m in d.groupby(['loss','seed']):
            x=m.set_index('arm')
            a,b=[np.array(json.loads(x.loc[k,'acc'])) for k in 'AB']
            old=b.argmin()
            turn.append([block,ev,stage,loss,seed,old,a.argmin(),a[old]-b[old],a[old]-a.min(),a.min()-b.min()])
        if block=='P4A' and ev=='primary':
            val=d[d.loss=='FastDRO'].pivot(index='seed',columns='arm',values='U').sort_index()
            for name,arr in [('U_A',val.A),('U_F',val.F),('U_B',val.B),('U_F-B',val.F-val.B)]:
                add([block,ev,stage,'Q5','FastDRO'],name,arr)
    pd.DataFrame(turn,columns=['block','test','stage','loss','seed','B_worst','A_worst','old_gain','gap','G']).to_csv(folder/'turnover.csv',index=False)
    out=pd.DataFrame(rows,columns=['block','test','stage','metric','loss','contrast','mean','lo95','hi95',*range(41001,41006)])
    out.to_csv(folder/'contrasts.csv',index=False)
    print(out.query("metric=='wga' and test=='primary' and stage=='selected'").iloc[:,:9].round(3).to_string(index=False))
def combine(D,I,W):
    matrix=pd.read_csv(D/'matrix.csv')
    token=sha((D/'bundle.json').read_bytes())
    assert token=='41b92b39dfa1899781d003854d2f116ac52cf2720050756d8459dbba6c807a74'
    for fn,h in json.loads((D/'bundle.json').read_bytes()).items():assert sha((D/fn).read_bytes())==h,fn
    assert len(matrix[matrix.part<=3])==45
    folder=W/'P4AB_joint'
    folder.mkdir(exist_ok=True,parents=True)
    assert len(matrix)==matrix.job_id.nunique()==60
    paths={};by_job={};seen={};checks=[];weights={};q5={};sources=[]
    for part in [1,2,3]:
        name=f'P4ABC_part{part}_results.zip'
        matches=list(set(p.resolve() for p in [*I.glob(name),W/name] if p.is_file()))
        if len(matches)!=1:raise FileNotFoundError(f'Attach exactly one {name}. Found {len(matches)}')
        paths[part]=matches[0]
        wb=part==4
        src='wb' if wb else 'nico'
        cfg=json.loads((D/(src+'.json')).read_bytes())
        mf=pd.read_csv(D/(src+'.csv'))
        va=mf[(mf.split_name==('selection' if wb else 'val_select'))&~mf.img_id.isin(cfg.get('excluded',[]))]
        y=va.y.to_numpy();g=va.group_id.to_numpy()
        jobs=matrix[matrix.part==part]
        with zipfile.ZipFile(paths[part]) as z:
            assert z.testzip() is None
            hashes=json.loads(z.read('hashes.json'))
            def get(key):
                data=z.read(key)
                assert sha(data)==hashes[key],key
                return data
            run=json.loads(get('run_lock.json'));cp=json.loads(get('checkpoint_lock.json'))
            assert run['part']==part and run['bundle']==token==sha(z.read('protocol/bundle.json'))
            assert run['images']==cfg['images_sha256'] and run['jobs']==jobs.job_id.tolist() and set(cp)==set(run['jobs'])
            for key,h in run['weights'].items():
                assert weights.setdefault(key,h)==h
            sources.append(dict(part=part,file=name,sha256=sha(paths[part].read_bytes()),torch=run['torch'],torchvision=run['torchvision']))
            for r in jobs.itertuples():
                key=r.job_id;c=cp[key]
                assert c['identity']==dict(job=key,vector=r.vector,bundle=token)
                hb=get(key+'/history.json');tb=get(key+'/trace.npz')
                assert sha(hb)==c['files']['history.json'] and sha(tb)==c['files']['trace.npz']
                hist=json.loads(hb)
                assert [h['epoch'] for h in hist]==list(range(100))
                for h in hist:
                    pred=np.asarray(h['pred']);assert pred.shape==y.shape
                    ok=pred==y
                    acc=np.bincount(g,weights=ok)/np.bincount(g)*100
                    np.testing.assert_allclose([ok.mean()*100,acc.min(),*acc],[h['avg'],h['wga'],*h['groups']],atol=1e-7,rtol=0)
                e=max(range(100),key=lambda i:(hist[i]['wga'],hist[i]['avg'],-i))
                assert e==c['epoch']
                by_job[key]=e
                with np.load(io.BytesIO(tb)) as zt:idx,v,skip,loss=[zt[k] for k in ['idx','v','skip','loss']]
                n=4795 if wb else 5400
                assert idx.shape==v.shape==loss.shape==(100,n) and idx.min()>=0 and idx.max()<n
                assert skip.shape==(100,(n+127)//128) and skip.sum(1).tolist()==[h['skipped'] for h in hist]
                assert np.isfinite(loss).all() and np.isfinite(v).all() and v.min()>-1e-7
                np.testing.assert_allclose(np.add.reduceat(v,np.arange(0,n,128),axis=1),1,atol=2e-5,rtol=0)
                np.testing.assert_allclose(np.add.reduceat(v.astype(float)*loss,np.arange(0,n,128),axis=1).mean(1),[h['loss'] for h in hist],atol=1e-5,rtol=1e-5)
                if not wb:
                    draw=sha(idx.tobytes())
                    assert seen.setdefault((r.arm,r.seed),draw)==draw
                    quant=np.load(D/'nico.npz')['quantile']
                    hit=(quant[idx]>=.8)
                    starts=np.arange(0,n,128)
                    uniform=np.add.reduceat(hit.astype(float),starts,axis=1)/np.diff(np.r_[starts,n])
                    actual=np.add.reduceat(hit*v.astype(float),starts,axis=1)
                    for stage,end in [('selected',e+1),('e100',100)]:
                        mask=~skip[:end]
                        q5[key,stage]=(100*uniform[:end][mask].mean(),100*actual[:end][mask].mean())
                checks.append([key,e+1,c['seconds'],c['resumed_at'],int(skip.sum()),hashes[key+'/trace.npz']])
    print('Verified 45 training records and 4500 validation epochs. Scoring holdout.')
    rows=[];group_rows=[];preds={}
    for part,path in paths.items():
        wb=part==4
        mf=pd.read_csv(D/('wb.csv' if wb else 'active.csv'))
        te=mf[mf.split_name=='test'].reset_index(drop=True)
        with zipfile.ZipFile(path) as z:
            b=z.read('holdout.npz');assert sha(b)==json.loads(z.read('hashes.json'))['holdout.npz']
        test=np.load(io.BytesIO(b));assert np.array_equal(test['ids'],te.img_id)
        preds['ids_'+str(part)]=test['ids']
        for r in matrix[matrix.part==part].itertuples():
            key=r.job_id
            for stage in ['selected','e100']:
                tag=key+'_'+stage
                pred=test[tag];preds[tag]=pred
                assert pred.shape==(len(te),) and pred.min()>=0 and pred.max()<(2 if wb else 6)
                uni,act=q5.get((key,stage),(np.nan,np.nan))
                for desc in (['primary'] if wb else ['primary','unique']):
                    mask=np.ones(len(te),dtype=bool) if desc=='primary' else ~te.omit_in_unique_sensitivity.to_numpy()
                    ok=pred[mask]==te.y.to_numpy()[mask];gg=te.group_id.to_numpy()[mask]
                    counts=np.bincount(gg)
                    acc=np.bincount(gg,weights=ok)/counts*100
                    rows.append(dict(job=key,block=r.block,loss=r.loss,seed=r.seed,arm=r.arm,stage=stage,test=desc,
                        epoch=by_job[key]+1 if stage=='selected' else 100,wga=acc.min(),avg=ok.mean()*100,
                        worst4=np.sort(acc)[:4].mean(),acc=json.dumps(acc.tolist()),Q5_uniform=uni,Q5_coeff=act,U=act-uni))
                    for group,x in enumerate(acc):group_rows.append([key,stage,desc,group,counts[group],x,int(x==acc.min())])
    metrics=pd.DataFrame(rows)
    assert len(metrics)==180
    metrics.to_csv(folder/'metrics.csv',index=False)
    pd.DataFrame(group_rows,columns=['job','stage','test','group','n','accuracy','worst']).to_csv(folder/'groups.csv',index=False)
    pd.DataFrame(checks,columns=['job','epoch','seconds','resume','skips','trace_sha']).to_csv(folder/'audit.csv',index=False)
    pd.DataFrame(sources).to_csv(folder/'sources.csv',index=False)
    np.savez_compressed(folder/'predictions.npz',**preds)
    tables(metrics,folder)
    with zipfile.ZipFile(W/'P4AB_joint_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in folder.iterdir():
            if f.is_file():z.write(f,f.name)
        for fn in ['bundle.json',*json.loads((D/'bundle.json').read_bytes())]:z.write(D/fn,'protocol/'+fn)
    print('Saved P4AB_joint_results.zip. Retain all four raw archives for audit.')

if __name__=="__main__":
    import sys
    combine(*[Path(q) for q in sys.argv[1:]])
