"""Offline CPU checks on the two released notebook payloads and a simulated merge."""
import os,sys,json,zipfile,hashlib,tempfile,io,base64,lzma,ast
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as temp:
    tmp=Path(temp)
    for i in [1,2]:
        p=D/f'Waterbirds_P2_Part{i}_2xT4.ipynb'
        assert p.stat().st_size<1000000
        nb=json.loads(p.read_bytes())
        codes=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for s in codes:compile(s,'nb','exec')
        blob=base64.b64decode(ast.parse(codes[1]).body[0].value.args[0].value)
        with zipfile.ZipFile(io.BytesIO(lzma.decompress(blob))) as z:
            for n in z.namelist():
                folder = D if (D/n).exists() else D.parent/'p1_clean'
                assert z.read(n)==(folder/n).read_bytes()
                (tmp/n).write_bytes(z.read(n))
        assert 'PART = '+str(i) in codes[0]
    sys.path.insert(0,str(tmp))
    os.environ.update(P2_TEMP=str(tmp/'cache'),P2_WORK=str(tmp/'work'),P2_INPUT=str(tmp/'input'))
    import worker as w, merge, torch
    w.W.mkdir();w.I.mkdir();w.T.mkdir(parents=True)
    torch.set_num_threads(3)
    tr,va,te=w.validate()
    print('Verified both embedded bundles and 30 jobs',len(tr),len(va),len(te),flush=True)
    assert w.best([dict(wga=1,avg=0),dict(wga=1,avg=1),dict(wga=1,avg=1)])==1
    # Check both objectives on real training images only when a source root is provided.
    if len(sys.argv)>1:
        root=Path(sys.argv[1]).resolve()
        w.prepare_input=lambda inputs,cache,names:root
        assert w.check_images()==w.cfg["images_sha256"]
        print("Verified all 11788 Waterbirds image hashes", flush=True)
        dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        w.images=root
        subset=tr.groupby("group_id").head(4)
        batch=next(iter(w.DataLoader(w.dataset(subset,True),batch_size=16)))
        for loss in ("CE","FastDRO"):
            state=w.setup(dev,41001)
            before=state[0].fc.weight.detach().clone()
            for _ in range(10):
                value,skip=w.step(state,dev,batch,loss)
                if not skip:break
            assert np.isfinite(value) and not skip and not torch.equal(state[0].fc.weight,before)
            print("Real training batch",dev,loss,"finite update",flush=True)
            del state
    dev=torch.device("cpu")
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc=torch.nn.Linear(3,2)
        def forward(self,x):return self.fc(x.mean((2,3)))
    w.make_resnet50=lambda dev,n:Tiny()
    ds=torch.utils.data.TensorDataset(torch.randint(0,255,(4795,3,8,8),dtype=torch.uint8),torch.arange(4795)%2,torch.arange(4795)%4)
    w.smoke(dev,ds)
    b1=next(iter(w.batches(ds,w.vec['A'],41001,5,True)))
    b2=next(iter(w.batches(ds,w.vec['A'],41001,5,True)))
    assert torch.equal(b1[0],b2[0])
    # Simulate both output files without scoring any new real model.
    rng=np.random.default_rng(42)
    for part in [1,2]:
        subset=w.jobs[w.jobs.part==part]
        lock=dict(part=part,jobs=subset.job_id.tolist(),bundle=w.sha256_file(tmp/'bundle.json'),images=w.cfg['images_sha256'])
        rec={};files={'run_lock.json':json.dumps(lock).encode()}
        data=dict(ids=te.img_id.to_numpy())
        for r in subset.itertuples():
            pred=rng.integers(0,2,len(va))
            st=w.metrics(va,pred)
            hist=json.dumps([dict(epoch=e,skipped=0,pred=pred.tolist(),**st) for e in range(100)]).encode()
            files[r.job_id+'/history.json']=hist
            rec[r.job_id]=dict(identity=w.marker(r),files={'history.json':w.digest(hist)},epoch=0,seconds=1,resumed_at=0)
            for stage in ['best','last']:data[r.job_id+'_'+stage]=rng.integers(0,2,len(te))
        files['checkpoint_lock.json']=json.dumps(rec).encode()
        b=io.BytesIO();np.savez(b,**data)
        files['holdout.npz']=b.getvalue()
        with zipfile.ZipFile(w.I/f'Waterbirds_P2_part{part}_results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name,arr in files.items():z.writestr(name,arr)
            z.writestr('hashes.json',json.dumps({k:w.digest(v) for k,v in files.items()}))
        if part==1:
            try:merge.combine()
            except RuntimeError as e:assert 'part2' in str(e)
            else:raise AssertionError('Early release')
    print('Simulated results only',flush=True)
    merge.combine()
    assert (w.W/'Waterbirds_P2_joint_results.zip').is_file()
    print('Passed simulated merge including missing part rejection and 10000 bootstrap samples')


