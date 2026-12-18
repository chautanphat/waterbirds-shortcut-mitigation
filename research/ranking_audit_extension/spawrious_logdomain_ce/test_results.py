from pathlib import Path
import tempfile,zipfile,lzma,hashlib,base64,io,json,numpy as np,pandas as pd,sys
D=Path(__file__).resolve().parent
nb=json.loads((D.parents[2]/'notebooks/Spawrious_Log64_CE_2xT4.ipynb').read_text(encoding='utf8'))
with tempfile.TemporaryDirectory(dir=D.parents[2]/'tmp') as t:
    src=Path(t)
    display=lambda x:None
    exec(''.join(nb['cells'][3]['source']))
    sys.path.insert(0,t)
    from analyze import analyze
    df=pd.read_csv(src/'manifest.csv')
    jobs=pd.read_csv(src/'matrix.csv')
    locked={};hold={}
    rng=np.random.default_rng(33)
    for r in jobs.itertuples():
        (src/r.job_id).mkdir()
        np.savez(src/r.job_id/'trace.npz',idx=rng.integers(0,2000,(100,2000),dtype=np.int16),skip=np.zeros((100,16),bool))
        locked[r.job_id]=dict(epoch=9)
        for name,k in [('test','test'),('audit','validation_audit')]:
            tab=df[df.split==k]
            hold[name+'_ids']=tab.index.to_numpy()
            for stage in ['selected','e100']:
                hold[name+'_'+r.job_id+'_'+stage]=rng.integers(0,4,len(tab))
    np.savez(src/'holdout.npz',**hold)
    (src/'checkpoint_lock.json').write_text(json.dumps(locked))
    analyze(src,src,src)
    paired=pd.read_csv(src/'paired.csv')
    assert len(paired)==20 and np.allclose(paired.D,2*paired.B-paired.A-paired.F)
    assert len(pd.read_csv(src/'intervals.csv'))==12
    print('Notebook unpack, integrity and synthetic summary OK')
