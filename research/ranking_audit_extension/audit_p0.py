"""CPU audit for the 100 observed fits. Run in the POTER checkout, with no -O.
Input paths are resolved relative to this file. The three external results may
be supplied in P0_RESULTS_DIR. ZIPs are read as data, never used as modules.
"""
from pathlib import Path
import sys, os, io, json, hashlib, subprocess, shutil, tempfile, ast, platform
import numpy as np
import pandas as pd
import scipy, matplotlib
from scipy.optimize import brentq
from zipfile import ZipFile
import check_baseline as control

if not __debug__: raise RuntimeError('Do not disable assertions')
D=Path(__file__).resolve().parent
root=D.parents[1]
paper=root/'paper_ot_rank'
old=root/'revision_ot_diagnostics/incoming_zips'
external=Path(os.environ.get('P0_RESULTS_DIR',str(Path.home()/'Downloads')))
out=Path(os.environ.get('P0_OUTPUT',str(D/'p0_evidence'))).resolve()
out.mkdir(exist_ok=True,parents=True)
seeds=list(range(41001,41006))
arms=['F','Neg','B','Pos','A']
losses=['CE','FastDRO']
sets=['Spawrious','NICO_B2']
def sha(b):return hashlib.sha256(b).hexdigest()
def csv(z,n):return pd.read_csv(io.BytesIO(z.read(n)),float_precision='round_trip')
def js(z,n):return json.loads(z.read(n))
def eq(x,y):np.testing.assert_array_equal(x,y)
def near(x,y,tol=1e-8):np.testing.assert_allclose(x,y,atol=tol,rtol=0)
def table(n,records):
    pd.DataFrame(records).to_csv(out/(n+'.csv'),index=False,lineterminator='\n')
def external_file(f):
    if (old/f).is_file():return old/f
    return external/f
def archive(p):
    if p not in archives:
        z=ZipFile(p)
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        sp='Spawrious' in p.name
        key='protocol/hashes.json' if sp else 'bundle/bundle_hashes.json'
        prefix=key.split('/')[0]+'/'
        checks=js(z,key)
        for n,h in checks.items():
            assert sha(z.read(prefix+n))==h,n
        meta=js(z,'status.json' if sp else 'environment.json')
        bundle=sha(z.read(key))
        assert bundle==meta['protocol' if sp else 'bundle_id']
        for n in z.namelist():
            if n.endswith('.py'):
                code.append(dict(archive=p.name,path=n,sha256=sha(z.read(n)),lf_sha256=sha(z.read(n).replace(b'\r\n',b'\n'))))
        sources.append(dict(file=p.name,sha256=sha(p.read_bytes()),bytes=p.stat().st_size,
            checked_members=len(checks),protocol_hash=bundle,model_files=sum(n.endswith(('.pt','.pth')) for n in z.namelist())))
        archives[p]=z
    return archives[p]
def fit_temperature(scores,y,basep,d):
    classes,ns=np.unique(y,return_counts=True)
    n=len(y); k=len(ns); ceiling=1/sum((1/k)**2/ns)
    def weights(temp):
        prob=np.empty(n);clip=0
        for c in classes:
            sub=scores[y==c]
            w=np.exp(-(sub-sub.min())/(temp+1e-12))
            w/=w.mean()+1e-12
            clip+=int((w>20).sum())
            w=np.minimum(w,20.)
            w/=w.mean()+1e-12
            prob[y==c]=w*(n/(k*len(w)))
        prob/=prob.mean()+1e-12
        return prob,clip
    def gap(T):
        u,_=weights(T)
        return u.sum()**2/((u*u).sum()+1e-12)/n-.43*ceiling/n
    assert gap(.001)<0<gap(100.)
    T=brentq(gap,.001,100.,xtol=1e-6)
    v,clipped=weights(T)
    v/=v.sum()
    near(v,basep,1e-12)
    ess=1/(basep@basep)
    near(ess/ceiling,.43,1e-8)
    return dict(dataset=d,N=n,T=T,ceiling=ceiling,ESS=ess,fraction=ess/ceiling,abs_residual=abs(ess/ceiling-.43),
                coverage=-np.expm1(n*np.log1p(-basep)).sum(),pre_cap_gt20=clipped,
                tied_excess=sum(len(y[y==c])-len(np.unique(basep[y==c])) for c in classes),
                max_abs_replay_error=max(abs(basep-v)))
def frame_ids(df,sp):
    return df.rename(columns={'archive_member':'img_id','group':'group_id','y':'y_true','pred':'y_pred'}) if sp else df
def run_audit():
    refdata={}
    for d in sets:
        sp=d==sets[0]
        a=np.load(paper/'analysis'/(d+'.npz'),allow_pickle=False)
        for li,L in enumerate(losses):
            lc='CE' if li==0 else 'DRO'
            z=archive(external_file(d+'_R6_Reverse_'+L+'_v1_curve_results.zip'))
            h=archive(old/('Spawrious_R6_AB_v1_results.zip' if sp else control.FILES[L]))
            key='protocol/manifest.csv' if sp else 'bundle/b2_manifest.csv'
            df=frame_ids(csv(h,key),sp).rename(columns={'split_name':'split','y':'y_true'})
            assert df.img_id.is_unique and df['image_path' if sp else 'img_path'].is_unique
            if sp:
                assert df.sha256.is_unique and df.rgb_sha256.is_unique
                assert sha(h.read(key))==js(h,'protocol/decision.json')['manifest_sha256']
                agg=frame_ids(csv(h,'predictions.csv'),True).query('loss==@lc')
                ap=csv(z,'assignments.csv');op=csv(h,'assignments.csv')
                full=csv(h,'protocol/sampling_probabilities.csv')
                eq(ap.archive_member,full.archive_member);eq(op.archive_member,full.archive_member)
                score=full.ot_score.values
                basep=full.matched.values
                eq(csv(z,'protocol/sampling_probabilities.csv').matched,basep)
            else:
                ndata=np.load(io.BytesIO(z.read('bundle/assignments.npz')))
                hab=np.load(io.BytesIO(h.read('bundle/assignments.npz')))
                scores=np.load(io.BytesIO(z.read('bundle/b2_ot_scores.npz')))
                assert str(scores['manifest'])==sha(z.read(key))
                assert z.read('bundle/b2_ot_scores.npz')==h.read('bundle/b2_ot_scores.npz')
                score=scores['f_star'];basep=ndata['p']
            alt=frame_ids(csv(z,key),sp).rename(columns={'split_name':'split','y':'y_true'})
            pd.testing.assert_frame_equal(alt,df[alt.columns])
            tr=df.query("split=='train'")
            y=tr.y_true.to_numpy(); g=tr.group_id.to_numpy()
            eq(g,a['train_group']);eq(basep,a['p'][0,-1])
            if sp:
                eq(tr.img_id,full.archive_member);eq(tr.y_true,full.y);eq(g,full.group)
                eq(ap['group'],g);eq(ap.y,y)
                eq(tr.conflict.sum(),240)
            else:
                eq(ndata['img_ids'],tr.img_id);eq(ndata['group_id'],g);eq(ndata['y_train'],y)
                eq(scores['img_ids'],tr.img_id);eq(scores['y_train'],y)
                eq((tr.role=='C').sum(),470)
            ng=len(a['classes'])
            for field,col in [('classes','breed' if sp else 'class_name'),('context','scene' if sp else 'context_name')]:
                eq(a[field][df.group_id.values],df[col].to_numpy())
            split_counts={'train':2000,'ot_reference':240,'test':1600,'validation_audit':800,'checkpoint':160} if sp else {'train':5400,'val_ref':360,'test':1800,'val_select':360}
            assert df.split.value_counts().to_dict()==split_counts
            eq(df[df.split==('checkpoint' if sp else 'val_select')].groupby('group_id').size(),np.full(ng,10))
            ref=df.query("split=='ot_reference'") if sp else df.query("split=='val_ref' and role=='C'")
            eq(ref.groupby('y_true').size(),np.full(4 if sp else 6,60 if sp else 50))
            if sp:assert ref.conflict.all()
            if li==0:
                budgets.append(fit_temperature(score,y,basep,d))
                for split,part in list(df.groupby('split'))+[('used_reference',ref)]:
                    splits.append(dict(dataset=d,split=split,n=len(part),groups=part.group_id.nunique(),
                       full_manifest_sha256=sha(h.read(key)),ids_sha256=sha(('\n'.join(map(str,part.img_id))).encode())))
            pred=frame_ids(csv(z,'predictions.csv'),sp)
            if not sp:pred['split']='test'
            assert len(pred)==25*(2400 if sp else 1800)
            metrics=csv(z,'metrics.csv').query("split=='test'")
            assert len(metrics)==25 and not metrics.duplicated(['arm','seed']).any()
            for si,seed in enumerate(seeds):
                order=np.arange(len(g))
                rng=np.random.default_rng(np.random.SeedSequence([20261210,seed]))
                for gid in range(ng):
                    mask=(g==gid);order[mask]=rng.permutation(order[mask])
                eq(basep[order],a['p'][si,2])
                if li==0:
                    v=a['p'][si]
                    tvs.append(dict(dataset=d,seed=seed,tv_BA=abs(v[2]-v[4]).sum()/2,tv_BF=abs(v[2]-v[0]).sum()/2))
                    for gid in range(ng):
                        part=v[:,g==gid];p=part[-1]
                        for row in part:eq(np.sort(p),np.sort(row))
                        cells.append(dict(dataset=d,seed=seed,group=gid,n=len(p),mass=p.sum(),
                          expected_unique=-np.expm1(len(g)*np.log1p(-p)).sum(),conditional_ess=p.sum()**2/(p@p),
                          entropy_nats=-np.sum((p/p.sum())*np.log(p/p.sum())),tie_excess=len(p)-len(np.unique(p))))
                for ai,arm in enumerate(arms):
                    hist=arm in ('A','B')
                    original=h if hist else z
                    vec=a['p'][si,ai]
                    if sp:
                        eq(ap[f'{arm}_{seed}'],vec)
                        if hist:eq(op[f'{arm}_{seed}'],vec)
                        run=f'runs/{seed}_{arm}_{lc}/'
                    else:
                        idx=arm+str(seed)
                        eq(ndata['p'][ndata[idx]],vec)
                        if hist:eq(hab['p'][hab[idx]],vec)
                        run=f'runs/{arm}_s{seed}/'
                        wp=csv(original,run+'sampling_probabilities.csv')
                        eq(wp.img_id,tr.img_id);eq(wp.group_id,g);near(wp.p,vec,1e-15)
                    history=csv(original,run+('history.csv' if sp else 'val.csv'))
                    eq(history.epoch,np.arange(100))
                    vg=history[[('g' if sp else 'val_g')+str(i) for i in range(ng)]]
                    near(vg.min(1),history.val_wga,.00011)
                    near(vg.mean(1),history.val_avg,.00011)
                    w=history[history.val_wga==history.val_wga.max()]
                    b=w[w.val_avg==w.val_avg.max()]
                    best=int(b.epoch.min())
                    m=metrics.query('seed==@seed and arm==@arm').iloc[0]
                    r=js(original,run+('done.json' if sp else 'validation_complete.json'))
                    c=r['config']
                    assert c['seed']==seed and c['epochs']==100 and r['best_epoch']==best==m.best_epoch
                    assert c['weight_decay']==1 and c.get('learning_rate',c.get('lr'))==1e-5 and c.get('batch',c.get('batch_size'))==128
                    if sp:
                        assert c['arm']==arm and c['loss']==lc and c['rho']==li*.5 and c['momentum']==.9
                        assert c['identity']==js(original,'status.json')['protocol']
                        assert c['weights']==control.TRAIN['pretrained_sha256']
                    else:
                        assert c['amp_fp16'] and c['augment_data'] and c['ot_summary']['mode']=='locked_assignment_'+arm
                        assert (c['fast_dro_rho'] or 0)==li*.5 and r['epochs_completed']==100
                        assert js(original,'environment.json')['pretrained_sha256']==control.TRAIN['pretrained_sha256']
                        assert js(original,run+'test_eval.json')['best_epoch']==best
                    for split in (['test','validation_audit'] if sp else ['test']):
                        sub=pred.query('seed==@seed and arm==@arm and split==@split').sort_values(['group_id','img_id'])
                        truth=df.query('split==@split').sort_values(['group_id','img_id'])
                        for col in ['img_id','group_id','y_true']:eq(sub[col],truth[col])
                        if not sp or hist:
                            raw=agg.query('seed==@seed and arm==@arm and split==@split') if sp else csv(original,run+'test_predictions.csv')
                            raw=raw.sort_values(['group_id','img_id'])
                            for col in ['img_id','group_id','y_true','y_pred']:eq(raw[col],sub[col])
                        ok=sub.y_true.eq(sub.y_pred).to_numpy().reshape(ng,-1)
                        eq(ok,a[split][li,si,ai])
                        acc=ok.mean(1)*100
                        if split=='test':
                            near([acc.min(),np.sort(acc)[:4].mean(),acc.mean()],[m.wga,m.worst4,m.overall])
                            if not sp:near(acc,js(original,run+'test_eval.json')['per_group'])
                    runs.append(dict(dataset=d,loss=L,arm=arm,seed=seed,historical=hist,source=Path(original.filename).name,
                        selected_epoch=best,ties_WGA=len(w),ties_both=len(b),test_wga=m.wga,worst4=m.worst4,overall=m.overall,
                        vector_sha256=sha(vec.astype('<f8').tobytes()),config_sha256=sha(json.dumps(c,sort_keys=True).encode()),
                        train_minutes=r.get('minutes',r.get('runtime_minutes')),spawrious_skips=history.skipped_steps.sum() if sp else None))
    assert len(runs)==100 and sum(r['historical'] for r in runs)==40
    s=pd.DataFrame(runs).sort_values(['dataset','loss','arm','seed'])
    q=pd.read_csv(paper/'review/R6_checkpoint_audit_100_fits.csv').rename(columns={'objective':'loss'}).sort_values(['dataset','loss','arm','seed'])
    for x,y in [('dataset','dataset'),('loss','loss'),('arm','arm'),('seed','seed'),('selected_epoch','selected_epoch_zero_based'),('ties_WGA','epochs_at_max_val_WGA'),('ties_both','epochs_at_max_val_WGA_and_best_val_avg')]:eq(s[x],q[y])
    for name,data in [('sources',sources),('code_hashes',code),('runs',runs),('temperature',budgets),('tv',tvs),('group_invariants',cells),('splits',splits)]:table(name,data)
    print('Verified',len(runs),'runs,',sum(s.ties_WGA>1),'WGA ties. Budgets:',budgets)

def replay():
    # Run the local, previously reviewed scripts on clean copies of packaged arrays.
    results=[]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp)
        ad=tmp/'analysis';ad.mkdir()
        with ZipFile(paper/'Who_Gets_the_Weight_Analysis.zip') as pack:
            for x in (paper/'analysis').iterdir():
                if x.suffix in ('.py','.npz','.csv'):
                    b=pack.read('analysis/'+x.name)
                    assert b==x.read_bytes()
                    if x.suffix in ('.py','.npz'):(ad/x.name).write_bytes(b)
        for name in ['recompute.py','figures.py']:
            subprocess.run([sys.executable,str(ad/name)],cwd=tmp,check=True)
        for f in sorted(list(ad.glob('*.csv'))+list((tmp/'figures').glob('*.pdf'))):
            original=paper/f.relative_to(tmp)
            assert f.read_bytes()==original.read_bytes(),str(f)
            results.append({'artifact':f.name,'sha256':sha(f.read_bytes()),'bytes':f.stat().st_size})
            shutil.copyfile(f,out/f.name)
        assert len(results)==10
    table('replay',results)
    print('Clean replay OK, 6 CSV + 4 PDF')

if __name__=='__main__':
    control.check_files()
    archives={};runs=[];cells=[];budgets=[];splits=[];tvs=[];sources=[];code=[]
    try:run_audit()
    finally:
        for z in archives.values():z.close()
    replay()
    (out/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        pandas=pd.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.system()),indent=2))

