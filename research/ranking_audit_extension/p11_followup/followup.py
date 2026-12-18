"""Run P8 ABF unchanged or K with a separate job signature, then merge strictly."""
from experiment import *
import experiment as e, subprocess, shutil
from wb_stats import summarize
SEEDS=list(range(81001,81006))
BASE=e.sig
assert BASE=='58089d2e19e99a5dbcb7e668fa1f10ed857b12dd526ecf24e2e78119db9ce13f'
EXT=sha(BASE.encode()+(D/'matched.npz').read_bytes()+(D/'PLAN.md').read_bytes()+(D/'followup.py').read_bytes())
abf=list(e.JOBS)
ks=[f'K_{s}' for s in SEEDS]
tr,va,te,ref=splits()
vec=e.get_vectors()
def verify_k():
    with np.load(D/'matched.npz',allow_pickle=False) as b:
        assert np.array_equal(b['ids'],tr.img_id) and np.array_equal(b['reference'],ref.img_id)
        w=b['K'];d=b['d']
    info=json.loads((D/'Waterbirds_K.json').read_bytes())
    assert sha(w.tobytes())==info['K_sha256'] and np.isfinite(d).all()
    assert info['features']==json.loads((D/'diagnostics.json').read_bytes())['features_sha256']
    a=vec['A'];p=a.astype(float)/a.astype(float).sum()
    for g in range(4):
        i=np.flatnonzero(tr.g.to_numpy()==g)
        ix=i[np.lexsort((tr.img_id.to_numpy()[i],d[i]))]
        assert np.array_equal(w[ix],np.sort(a[i])[::-1])
    for v in [*vec.values(),w]:
        q=v.astype(float)/v.astype(float).sum()
        assert abs(1/(q@q)-330.9628284241643)<1e-7
        np.testing.assert_allclose(np.bincount(tr.g,weights=q),info['group_mass'],atol=1e-12,rtol=0)
        assert abs((-np.expm1(len(q)*np.log1p(-q))).sum()-info['coverage'])<1e-8
    vec['K']=w
    assert abs(abs(p-w.astype(float)/w.astype(float).sum()).sum()/2-info['tv_A_K'])<1e-9
verify_k()
def configure(j):
    e.sig=EXT if j.startswith('K_') else BASE
    e.JOBS=ks if j.startswith('K_') else abf
    e.get_vectors=lambda:vec
def validate(x,j,done):
    configure(j)
    (e.valid_result if done else e.valid_ck)(x,j)
    check(x['weight_hash']==sha(e.vector(vec,j).tobytes()),'wrong vector '+j)
    check([h['epoch'] for h in x['hist']]==list(range(1,len(x['hist'])+1)),'epochs')
    check(x['epoch']==len(x['hist']),'length')
    for idx in {0,len(x['hist'])-1}:
        seed=int(j.split('_')[1])
        gen=torch.Generator().manual_seed(int(np.random.SeedSequence([seed,idx+1,1,8]).generate_state(1)[0]))
        draw=torch.multinomial(torch.as_tensor(e.vector(vec,j),dtype=torch.double),4795,True,generator=gen)
        check(sha(draw.numpy().astype('<i4').tobytes())==x['hist'][idx]['draws'],'sampler replay '+j)
def restore_all():
    S.mkdir(exist_ok=True,parents=True)
    # Source files from attached archives are never executed.
    files=set()
    for stem in ('P8_WB_','P11_WB_'):
        files.update(I.rglob(stem+'*.zip'))
    dirs={f.parent for f in I.rglob('A_81001.json')}|{f.parent for f in I.rglob('K_8100?.json')}|{f.parent for f in I.rglob('*_8100?.pt')}
    sources=[S,D/'prior']+sorted(files|dirs)
    for src in sources:
        z=zipfile.ZipFile(src) if src.is_file() else None
        try:
            names=set(z.namelist()) if z else {f.name for f in src.glob('*')}
            for j in abf+ks:
                r,c=result(j),checkpoint(j)
                if r.name in names:
                    raw=z.read(r.name) if z else (src/r.name).read_bytes()
                    obj=json.loads(raw);validate(obj,j,True)
                    if r.exists():
                        old=json.loads(r.read_bytes())
                        check(all(old[a]==obj[a] for a in ['selected','epoch300','best_epoch','weight_hash']),'conflicting results '+j)
                    else:atomic(r,lambda f:f.write(raw))
                elif c.name in names and not r.exists():
                    with (z.open(c.name) if z else (src/c.name).open('rb')) as stream:
                        obj=torch.load(stream,map_location='cpu',weights_only=True)
                    validate(obj,j,False)
                    if c.exists() and src!=S:
                        old=loadpt(c);validate(old,j,False)
                        n=min(obj['epoch'],old['epoch'])
                        check(all(u['draws']==v['draws'] and u['correct']==v['correct'] for u,v in zip(old['hist'][:n],obj['hist'][:n])),'conflicting checkpoints '+j)
                        if old['epoch']>=obj['epoch']:continue
                    if src!=S:atomic(c,lambda f:torch.save(obj,f))
        finally:
            if z:z.close()
    return {j:(300 if result(j).exists() else loadpt(checkpoint(j))['epoch'] if checkpoint(j).exists() else 0) for j in abf+ks}
def pack_all():
    records={}
    for j in abf+ks:
        if result(j).exists():
            x=json.loads(result(j).read_bytes());validate(x,j,True);records[j]=x
    complete=all(j in records for j in abf)
    full=complete and all(j in records for j in ks)
    tag='ABFK_results' if full else 'ABF_results' if complete and not any(result(j).exists() or checkpoint(j).exists() for j in ks) else 'resume'
    target=W/('P11_WB_'+tag+'.zip')
    paths={}
    for j in abf+ks:
        f=result(j) if j in records else checkpoint(j)
        if f.exists():paths[f.name]=f
    for f in D.iterdir():
        if f.is_file():paths['protocol/'+f.name]=f
    if complete:
        for which in (['ABF','ABFK'] if full else ['ABF']):
            q=W/('P11_'+which)
            summarize(records,va,te,q,which=='ABFK')
            for f in q.iterdir():
                if f.suffix in {'.csv','.tex'}:paths[which+'/'+f.name]=f
    def write(stream):
        with zipfile.ZipFile(stream,'w',allowZip64=True) as z:
            for name,f in paths.items():z.write(f,name,compress_type=zipfile.ZIP_STORED if f.suffix=='.pt' else zipfile.ZIP_DEFLATED)
            z.writestr('sha256.json',json.dumps({n:sha256_file(f) for n,f in paths.items()},indent=2))
    atomic(target,write)
    with zipfile.ZipFile(target) as archive:assert archive.testzip() is None
    print('Saved',target,'ABF',sum(j in records for j in abf),'/15  K',sum(j in records for j in ks),'/5',flush=True)
    if complete:
        from refresh import article
        print('Refreshed paper',article(D/'template',W/'P11_ABF',W))
    return target
def launch():
    mode=os.environ['P11_MODE']
    assert mode in ('check','merge','p0','p1','both')
    progress=restore_all()
    print('Epochs',progress,'| K TV 0.39609, ESS 330.96283',flush=True)
    if mode=='check':return
    if mode=='merge':return pack_all()
    part=int(os.environ.get('P11_PART','0'))
    assert part in (0,1,2,3)
    kscope={0:ks,1:ks[:2],2:ks[2:4],3:ks[4:]}[part]
    todo=[j for j in (abf if mode=='p0' else kscope if mode=='p1' else abf+kscope) if not result(j).exists()]
    if not todo:return pack_all()
    if mode in ('p0','both'):
        check(all(result(j).exists() or checkpoint(j).exists() for j in ['A_81005','B_81005']),'Attach the latest P8_WB_resume.zip, P8_WB_results.zip or P11 output. Refusing to restart A/B from scratch.')
    todo.sort(key=lambda j:(j in ks,-(300-progress[j])))
    deadline=time.time()+float(os.environ['P11_HOURS'])*3600
    print('Queue',todo,flush=True)
    prepare()
    live={}
    try:
        while todo or live:
            for gpu,(j,p) in list(live.items()):
                if p.poll() is not None:
                    del live[gpu];check(p.returncode==0,'worker failed '+j)
                    if not result(j).exists():todo=[]
            if time.time()+240>=deadline:todo=[]
            for gpu in (0,1):
                if gpu not in live and todo:
                    j=todo.pop(0)
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
                    print('GPU',gpu,j,flush=True)
                    live[gpu]=(j,subprocess.Popen([sys.executable,'-u',str(D/'followup.py'),j,str(deadline)],env=env))
            if live:time.sleep(4)
    finally:
        for j,p in live.values():
            if p.poll() is None:p.terminate()
            p.wait()
        pack_all()
if __name__=='__main__':
    if len(sys.argv)>1:
        j=sys.argv[1];assert j in abf+ks
        configure(j)
        import train
        train.train(j,float(sys.argv[2]))
    else:launch()
