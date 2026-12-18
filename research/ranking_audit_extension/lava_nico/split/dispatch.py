"""Run one static slice of the original 15 jobs. Keep the parent worker and weights byte-identical."""
import json,sys,os,time,zipfile,signal,traceback
from pathlib import Path
import numpy as np
import worker as w
from worker import torch
D=w.D
W=w.W
TOKEN=w.sha256_file(D/'bundle.json')
def select(part):
    assert part in (1,2)
    tr,va,te=w.validate()
    alljobs=w.jobs.copy()
    full=alljobs.job_id.tolist()
    assert full==[f'{arm}_{s}' for s in range(41001,41006) for arm in 'ABF']
    jobs=alljobs.iloc[:8].copy() if part==1 else alljobs.iloc[8:].copy()
    jobs['part']=part
    assert jobs.groupby('lane').size().tolist()==([4,4] if part==1 else [4,3])
    w.jobs=jobs
    w.validate=lambda:(tr,va,te)
    w.base=lambda p:W/f'NICO_LAVA_P{p}_runs'
    return jobs,full

def run_lane(part,lane):
    import fcntl
    assert lane in (0,1)
    with (w.T/f'gpu_{lane}.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stop(*_):(W/'NICO_LAVA_STOP').touch()
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        root=w.base(part)
        lock=w.load(root/'run_lock.json')
        assert lock['bundle']==TOKEN and lock['part']==part and lock['jobs']==w.jobs.job_id.tolist()
        tr,va,_=w.validate()
        queue=list(w.jobs[w.jobs.lane==lane].itertuples())
        pending=[]
        for r in queue:
            folder=root/r.job_id
            if (folder/'complete.json').is_file():
                w.done(folder,r)
                print('Verified, skip',r.job_id,flush=True)
            else:pending.append(r)
        print('Queue',lane,[r.job_id for r in pending],flush=True)
        if not pending or w.stopping():return
        train=w.dataset(tr,True)
        val=w.eval_loader(w.dataset(va))
        start=time.monotonic()
        for j,r in enumerate(pending,1):
            if w.stopping() or w.fit(r,torch.device('cuda:0'),train,val,va) is False:break
            print('GPU',lane,j,'/',len(pending),'new fits in',round((time.monotonic()-start)/60,1),'min',flush=True)

def seal(part,dev):
    root=w.base(part)
    _,_,te=w.validate()
    lock=w.load(root/'run_lock.json')
    assert lock['bundle']==TOKEN and lock['part']==part and lock['jobs']==w.jobs.job_id.tolist()
    rows=list(w.jobs.itertuples())
    locked={r.job_id:w.done(root/r.job_id,r) for r in rows}
    w.put(root/'checkpoint_lock.json',locked)
    loader=w.eval_loader(w.dataset(te))
    model=w.make_model(dev,'LAVA')
    saved={'ids':te.img_id.to_numpy()}
    for r in rows:
        print('Exporting predictions',r.job_id,flush=True)
        for tag in ['selected','e100']:
            state=w.read(root/r.job_id/('best.pt' if tag=='selected' else 'e100.pt'))
            assert state['epoch']==(locked[r.job_id]['epoch'] if tag=='selected' else 99)
            model.load_state_dict(state['model'])
            saved[r.job_id+'_'+tag]=w.predict(model,dev,loader).astype(np.uint8)
            del state
    np.savez(root/'holdout.npz',**saved)
    files=['run_lock.json','checkpoint_lock.json','holdout.npz']+[r.job_id+'/'+f for r in rows for f in ('history.json','trace.npz')]
    index=dict(version='lava-abf-split-1',part=part,bundle=TOKEN,jobs=lock['jobs'],
               dispatcher=w.sha256_file(D/'dispatch.py'),hashes={f:w.sha256_file(root/f) for f in files})
    name=W/f'NICO_LAVA_P{part}_results.zip'
    tmp=name.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(root/f,f)
        z.writestr(f'part_{part}.json',json.dumps(index,indent=2))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(name)
    print('Done:',name,flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    part=int(sys.argv[2])
    torch.set_num_threads(2)
    jobs,full=select(part)
    try:
        if mode=='prepare':
            w.preflight(part)
            path=w.base(part)/'run_lock.json'
            lock=w.load(path)
            lock.update(all_jobs=full,part=part,scope='Freeze local checkpoints before export. Compute test metrics only in the joint merge.')
            w.put(path,lock)
        elif mode=='train':run_lane(part,int(sys.argv[3]))
        elif mode=='seal':seal(part,torch.device('cuda:0'))
        else:raise ValueError(mode)
    except Exception:
        with (W/f'NICO_LAVA_P{part}_errors.log').open('a') as f:traceback.print_exc(file=f)
        raise
