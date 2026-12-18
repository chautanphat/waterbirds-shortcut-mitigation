"""CPU-only merge. Never execute files from the attached outputs."""
import io,os,hashlib,json,shutil,tempfile,zipfile
from pathlib import Path
import pandas as pd
import numpy as np

def source(inputs,part):
    tag=f'part_{part}.json'
    archive=f'NICO_LAVA_P{part}_results.zip'
    paths=[];folders=[];seen=set()
    for d,sub,files in os.walk(inputs,followlinks=True):
        p=Path(d).resolve()
        if p in seen:sub.clear();continue
        seen.add(p)
        if archive in files:paths.append(p/archive)
        if tag in files and 'holdout.npz' in files:folders.append(p)
    candidates=paths or folders
    if len(candidates)!=1:raise ValueError(f'Expected one {archive} or extracted folder with {tag}. Found {candidates}')
    return candidates[0]

def merge(inputs,work,src,analyze):
    sha=lambda b:hashlib.sha256(b).hexdigest()
    token=sha((src/'bundle.json').read_bytes())
    jobs=pd.read_csv(src/'matrix.csv')
    assert len(jobs)==jobs.job_id.nunique()==15 and set(jobs.seed)==set(range(41001,41006))
    assert set(jobs.job_id)=={f'{a}_{s}' for s in range(41001,41006) for a in 'ABF'}
    active=pd.read_csv(src/'active.csv')
    ids=active[active.split_name=='test'].img_id.to_numpy()
    assert len(ids)==1792
    target=work/'NICO_LAVA_results.zip'
    tables=work/'NICO_LAVA_tables'
    tables.mkdir(parents=True,exist_ok=True)
    sources={};preds=dict(ids=ids);locks={};parts={};audits=[]
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        root=Path(scratch)
        for part in (1,2):
            inp=source(inputs,part);print('Part',part,inp)
            group=jobs.iloc[:8] if part==1 else jobs.iloc[8:]
            tag=f'part_{part}.json'
            expected=group.job_id.tolist()
            archive=zipfile.ZipFile(inp) if inp.is_file() else None
            try:
                def read(name):
                    if archive:
                        if archive.getinfo(name).file_size>30_000_000:raise ValueError(name)
                        return archive.read(name)
                    return (inp/name).read_bytes()
                idx=json.loads(read(tag))
                assert idx['version']=='lava-abf-split-1' and idx['part']==part
                assert idx['jobs']==expected and idx['bundle']==token
                assert idx['dispatcher']==sha((src/'dispatch.py').read_bytes())
                required={'run_lock.json','checkpoint_lock.json','holdout.npz'}|{j+'/'+f for j in expected for f in ('history.json','trace.npz')}
                assert set(idx['hashes'])==required
                def verified(name):
                    b=read(name)
                    if sha(b)!=idx['hashes'][name]:raise ValueError('Invalid checksum: '+name)
                    return b
                lock=json.loads(verified('run_lock.json'))
                assert lock['part']==part and lock['jobs']==expected and lock['bundle']==token and lock['all_jobs']==jobs.job_id.tolist()
                assert lock['images']==json.loads((src/'nico.json').read_text())['images_sha256']
                rec=json.loads(verified('checkpoint_lock.json'))
                assert set(rec)==set(expected) and not set(locks).intersection(rec)
                for r in group.itertuples():
                    j=r.job_id;item=rec[j]
                    assert item['identity']==dict(job=j,bundle=token,vector=r.vector)
                    (root/j).mkdir()
                    for fn in ('history.json','trace.npz'):
                        b=verified(j+'/'+fn)
                        assert sha(b)==item['files'][fn]
                        (root/j/fn).write_bytes(b)
                    hist=json.loads((root/j/'history.json').read_bytes())
                    assert [h['epoch'] for h in hist]==list(range(100))
                    k=max(range(100),key=lambda i:(hist[i]['wga'],hist[i]['avg'],-i))
                    assert k==item['epoch']
                    audits.append(dict(job=j,part=part,lane=r.lane))
                with np.load(io.BytesIO(verified('holdout.npz')),allow_pickle=False) as p:
                    np.testing.assert_array_equal(p['ids'],ids)
                    keys={j+'_'+tag2 for j in expected for tag2 in ('selected','e100')}
                    assert set(p.files)==keys|{'ids'}
                    for key in keys:
                        v=p[key]
                        assert v.shape==ids.shape and v.dtype==np.uint8 and v.max()<6
                        preds[key]=v
                locks.update(rec);parts[str(part)]=lock;sources[str(part)]=idx
                print('Verified',len(rec),'jobs')
            finally:
                if archive:archive.close()
        assert set(locks)==set(jobs.job_id) and len(preds)==31
        if parts['1']['torch']!=parts['2']['torch'] or parts['1']['torchvision']!=parts['2']['torchvision']:
            print('Note: PyTorch/torchvision versions differ. Both versions are recorded in run_lock.json.')
        (root/'run_lock.json').write_text(json.dumps(dict(bundle=token,jobs=jobs.job_id.tolist(),parts=parts),indent=2))
        (root/'checkpoint_lock.json').write_text(json.dumps(locks,indent=2))
        (root/'part_manifests.json').write_text(json.dumps(sources,indent=2))
        np.savez(root/'holdout.npz',**preds)
        analyze(src,root,tables)
        audit=pd.read_csv(tables/'training_audit.csv')
        audit.merge(pd.DataFrame(audits),on=['job','lane'],validate='one_to_one').to_csv(tables/'training_audit.csv',index=False)
        assert len(audit)==15 and len(pd.read_csv(tables/'paired.csv'))==60 and len(pd.read_csv(tables/'summary.csv'))==84
        tmp=target.with_suffix('.tmp')
        hashes={}
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            def add(path,name):
                b=path.read_bytes();hashes[name]=sha(b);z.writestr(name,b)
            for f in sorted(root.rglob('*')):
                if f.is_file():add(f,f.relative_to(root).as_posix())
            for name in ('metrics','groups','training_audit','summary','paired'):add(tables/(name+'.csv'),'tables/'+name+'.csv')
            for name in [*json.loads((src/'bundle.json').read_bytes()),'bundle.json','dispatch.py','merge.py']:add(src/name,'protocol/'+name)
            z.writestr('hashes.json',json.dumps(hashes,indent=2))
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        tmp.replace(target)
    return target
