"""Offline CPU checks on the two released notebook payloads and a simulated merge."""
import os,sys,json,zipfile,hashlib,tempfile,io,base64,lzma,ast
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=D) as temp:
    tmp=Path(temp)
    for i in [1,2]:
        p=D/f'NICO_P1v2_Part{i}_2xT4.ipynb'
        assert p.stat().st_size<1000000
        nb=json.loads(p.read_bytes())
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for s in codes:compile(s,'nb','exec')
        blob=base64.b64decode(ast.parse(codes[1]).body[0].value.args[0].value)
        with zipfile.ZipFile(io.BytesIO(lzma.decompress(blob))) as z:
            for n in z.namelist():
                assert z.read(n)==(D/n).read_bytes()
                (tmp/n).write_bytes(z.read(n))
        assert 'PART = '+str(i) in codes[0]
    sys.path.insert(0,str(tmp))
    os.environ.update(P1_TEMP=str(tmp/'cache'),P1_WORK=str(tmp/'work'),P1_INPUT=str(tmp/'input'))
    import worker as w, merge, torch, assign
    w.W.mkdir();w.I.mkdir();w.T.mkdir(parents=True)
    torch.set_num_threads(3)
    tr,va,te=w.validate()
    print('Verified both embedded bundles and 30 jobs',len(tr),len(va),len(te),flush=True)
    a,f=assign.assign(np.array([1,1,2]),np.array([8,1,5]),np.array([.2,.3,.5]),np.zeros(3))
    assert np.array_equal(a,[.3,.2,.5]) and np.array_equal(f,[.3,.5,.2])
    assert w.best([dict(wga=1,avg=0),dict(wga=1,avg=1),dict(wga=1,avg=1)])==1
    # Exercise both losses with the real pretrained model on CPU in a tiny batch.
    dev=torch.device('cpu')
    for loss in ['CE','FastDRO']:
        state=w.setup(dev,41001)
        before=state[0].fc.weight.detach().clone()
        value,skip=w.step(state,dev,(torch.randint(0,255,(4,3,224,224),dtype=torch.uint8),torch.arange(4),None),loss)
        assert np.isfinite(value) and not skip and not torch.equal(state[0].fc.weight,before)
        print('CPU finite update',loss,flush=True)
        del state
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc=torch.nn.Linear(3,6)
        def forward(self,x):return self.fc(x.mean((2,3)))
    w.make_resnet50=lambda dev,n:Tiny()
    ds=torch.utils.data.TensorDataset(torch.randint(0,255,(5400,3,8,8),dtype=torch.uint8),torch.arange(5400)%6,torch.arange(5400)%36)
    w.smoke(dev,ds)
    b1=next(iter(w.batches(ds,w.vec['A_alt'],41001,5,True)))
    b2=next(iter(w.batches(ds,w.vec['A_alt'],41001,5,True)))
    assert torch.equal(b1[0],b2[0])
    # Simulate both output files without scoring any new real model.
    rng=np.random.default_rng(42)
    for part in [1,2]:
        subset=w.jobs[w.jobs.part==part]
        lock=dict(part=part,jobs=subset.job_id.tolist(),bundle=w.sha256_file(tmp/'bundle.json'),images=w.cfg['images_sha256'])
        rec={};files={'run_lock.json':json.dumps(lock).encode()}
        data=dict(ids=te.img_id.to_numpy())
        for r in subset.itertuples():
            pred=rng.integers(0,6,len(va))
            st=w.metrics(va,pred)
            hist=json.dumps([dict(epoch=e,skipped=0,pred=pred.tolist(),**st) for e in range(100)]).encode()
            files[r.job_id+'/history.json']=hist
            rec[r.job_id]=dict(identity=w.marker(r),files={'history.json':w.digest(hist)},epoch=0,seconds=1,resumed_at=0)
            for stage in ['best','last']:data[r.job_id+'_'+stage]=rng.integers(0,6,len(te))
        files['checkpoint_lock.json']=json.dumps(rec).encode()
        b=io.BytesIO();np.savez(b,**data)
        files['holdout.npz']=b.getvalue()
        with zipfile.ZipFile(w.I/f'NICO_P1v2_part{part}_results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name,arr in files.items():z.writestr(name,arr)
            z.writestr('hashes.json',json.dumps({k:w.digest(v) for k,v in files.items()}))
        if part==1:
            try:merge.combine()
            except RuntimeError as e:assert 'part2' in str(e)
            else:raise AssertionError('Early release')
    print('Simulated results only',flush=True)
    merge.combine()
    assert (w.W/'NICO_P1v2_joint_results.zip').is_file()
    print('Passed simulated merge including missing part rejection and 10000 bootstrap samples')
    w.vec.close()

