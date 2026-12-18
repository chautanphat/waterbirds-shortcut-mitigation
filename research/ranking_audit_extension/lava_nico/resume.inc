def stopping():
    return (W/'NICO_LAVA_STOP').exists() or time.time()>=float(os.getenv("LAVA_DEADLINE","inf"))

def checkpoint(path,state):
    tmp=path.parent/'saving.tmp'
    torch.save(state,tmp)
    if path.is_file():path.replace(path.parent/'previous.pt')
    tmp.replace(path)

def partial(p,row):
    s=read(p)
    assert s['identity']==marker(row)
    n=len(s['history'])
    assert 1<=n<=100 and n==len(s['trace'])
    assert s['chosen']['epoch']==best(s['history'])
    assert [h['epoch'] for h in s['history']]==list(range(n))
    assert set(s['fixed'])==({'e100.pt'} if n==100 else set())
    for f,h in s['fixed'].items():assert sha256_file(p.parent/f)==h
    assert all(k in s for k in ('model','opt','sc','chosen','seconds'))
    return n,s['fixed']

def atomic_copy(src,dst):
    if src.resolve()==dst.resolve():return
    temp=dst.with_suffix('.copying')
    shutil.copyfile(src,temp)
    assert sha256_file(src)==sha256_file(temp)
    temp.replace(dst)

def restore_part(part):
    root=base(part);root.mkdir(parents=True,exist_ok=True)
    token=sha256_file(D/'bundle.json')
    if (root/'run_lock.json').exists() and load(root/'run_lock.json')['bundle']!=token:
        raise RuntimeError('Existing run uses different configuration. Use a fresh session.')
    roots=[root]
    if os.getenv('LAVA_ARCHIVE_ROOT'):
        archive=Path(os.environ['LAVA_ARCHIVE_ROOT'])
        assert load(archive/'run_lock.json')['bundle']==token
        roots.append(archive)
    if I.exists():
        # Kaggle may mount an earlier output with or without its top-level folder.
        for folder,subs,files in os.walk(I,followlinks=True):
            if 'run_lock.json' not in files:continue
            parent=Path(folder)
            try:lock=load(parent/'run_lock.json')
            except Exception:continue
            if lock.get('bundle')==token:
                if parent.resolve()!=root.resolve():roots.append(parent)
                subs.clear()
            elif parent.name==root.name:print('Ignored incompatible run',parent)
    print('Resume roots:',list(map(str,roots)),flush=True)
    for row in jobs.itertuples():
        dest=root/row.job_id
        folders=[r/row.job_id for r in roots if (r/row.job_id).is_dir()]
        if not folders:continue
        errors=[];finished=False
        for src in folders:
            if not (src/'complete.json').is_file():continue
            try:rec=done(src,row)
            except Exception as e:
                errors.append((str(src),type(e).__name__));continue
            dest.mkdir(exist_ok=True)
            for f in [*rec['files'],'complete.json']:atomic_copy(src/f,dest/f)
            done(dest,row)
            print('COMPLETE',row.job_id,'from',src,flush=True)
            finished=True;break
        if finished:continue
        options=[]
        for src in folders:
            for key in ('resume.pt','previous.pt'):
                p=src/key
                if not p.is_file():continue
                try:n,fixed=partial(p,row)
                except Exception as e:
                    errors.append((str(p),repr(e)));continue
                options.append((n,p,fixed))
        if not options:
            if errors:raise RuntimeError(f'No valid checkpoint for {row.job_id}: {errors}')
            continue
        n,p,fixed=max(options,key=lambda x:x[0])
        if errors:print('Invalid snapshot, falling back:',errors,flush=True)
        dest.mkdir(exist_ok=True)
        for f in fixed:atomic_copy(p.parent/f,dest/f)
        atomic_copy(p,dest/'resume.pt')
        if (dest/'complete.json').is_file():(dest/'complete.json').unlink()
        print('RESUME',row.job_id,'after',n,'epochs from',p,flush=True)
