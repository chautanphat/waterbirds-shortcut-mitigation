"""Waterbirds P2 worker. Two independent processes with one visible T4 each."""
import hashlib, json, sys, os, shutil, time, tempfile, zipfile, traceback, platform
from pathlib import Path
import numpy as np, pandas as pd, torch, torchvision
from torch.utils.data import DataLoader,WeightedRandomSampler
from historical import (AdaptiveRamDataset,build_tensor_train_transform,normalize_u8_batch,
                        chi2_fast_dro_loss,make_resnet50,set_seed,sha256_file)
from check_input import prepare_input
D=Path(__file__).resolve().parent
cfg=json.loads((D/'P2_protocol.json').read_text())
jobs=pd.read_csv(D/'matrix.csv')
mf=pd.read_csv(D/'manifest.csv')
with np.load(D/'assignments.npz', allow_pickle=False) as arrays:
    vec = {name: arrays[name] for name in arrays.files}
W=Path(os.getenv('P2_WORK','/kaggle/working'))
I=Path(os.getenv('P2_INPUT','/kaggle/input'))
T=Path(os.getenv('P2_TEMP','/kaggle/temp'))/'wb_p2'
images=T/'train'
digest=lambda b:hashlib.sha256(b).hexdigest()
load=lambda p:json.loads(p.read_text())
def put(p,item):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(item,indent=2,allow_nan=False))
    tmp.replace(p)
def save(p,item):
    tmp=p.with_suffix('.tmp')
    torch.save(item,tmp)
    tmp.replace(p)
def read(p):
    return torch.load(p,map_location='cpu',weights_only=True)
def dist(row):
    return vec['B'+str(row.seed) if row.arm=='B' else row.arm]
def splits():
    return [mf[mf.split_name == name].reset_index(drop=True)
            for name in ("train", "selection", "test")]


def validate():
    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable validation")
    for name, expected in load(D / "bundle.json").items():
        if name != "notebook_template":
            assert sha256_file(D / name) == expected, name
    assert len(mf) == mf.img_id.nunique() == mf.img_filename.nunique() == 11788
    assert (mf.group_id // 2 == mf.y).all()
    for split in ("train", "reference", "selection", "test"):
        counts = mf[mf.split_name == split].groupby("group_id").size()
        assert counts.reindex(range(4), fill_value=0).tolist() == cfg["split"][split]
    tr, va, te = splits()
    assert np.array_equal(tr.img_id, vec["ids"]) and np.array_equal(tr.group_id, vec["g"])
    assert len(jobs) == jobs.job_id.nunique() == 30
    assert jobs.groupby("part").size().tolist() == [15,15]
    assert set(jobs.job_id) == {f"{loss}_{arm}_{seed}" for loss in ("CE","FastDRO")
                               for arm in "ABF" for seed in cfg["seeds"]}
    ceiling = 1 / (.25 / np.bincount(tr.y)).sum()
    p = vec["A"]
    for row in jobs.itertuples():
        assert row.job_id == f"{row.loss}_{row.arm}_{row.seed}"
        values = dist(row)
        assert np.isfinite(values).all() and values.min() > 0
        assert np.allclose(np.bincount(tr.y, weights=values), [.5,.5], atol=1e-12, rtol=0)
        assert abs(1 / (values @ values) / ceiling - .43) < 1e-9
        rng = np.random.default_rng(row.seed)
        for group in range(4):
            ix = np.flatnonzero(vec["g"] == group)
            ordered = ix[np.lexsort((vec["ids"][ix], p[ix]))]
            assert np.array_equal(np.sort(values[ix]), p[ordered])
            assert np.array_equal(vec["F"][ordered], p[ordered[::-1]])
            if row.arm == "B":
                assert np.array_equal(values[ix], rng.permutation(p[ix]))
    return tr, va, te


def check_images():
    root = prepare_input(I, T, mf.img_filename.tolist())
    hashes = [sha256_file(root / name) for name in mf.sort_values("img_id").img_filename]
    value = digest(("\n".join(hashes)).encode())
    if value != cfg["images_sha256"] or len(set(hashes)) != 11788:
        raise ValueError("Image mismatch. Attach the original Waterbirds tree or Stanford archive.")
    return value


def dataset(df,train=False):
    return AdaptiveRamDataset([str(images/p) for p in df.img_filename],df.y,df.group_id,df.img_id,
                 is_train=train,tfm=build_tensor_train_transform(True) if train else None)
def setup(dev,seed):
    set_seed(seed)
    model=make_resnet50(dev,2)
    opt=torch.optim.SGD(model.parameters(),lr=1e-5,momentum=.9,weight_decay=1.)
    scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda')
    return model,opt,scaler
def normalize(x,dev):
    return normalize_u8_batch(x.to(dev,non_blocking=True),*[
        torch.tensor(v,device=dev).view(1,3,1,1) for v in [[.485,.456,.406],[.229,.224,.225]]])
def step(state,dev,batch,loss):
    model,opt,scaler=state
    x,y,_=batch
    x=normalize(x,dev)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda',enabled=dev.type=='cuda'):
        logits=model(x)
    per=torch.nn.functional.cross_entropy(logits.float(),y.to(dev),reduction='none')
    obj=per.mean() if loss=='CE' else chi2_fast_dro_loss(per,.5)[0]
    if not torch.isfinite(obj):raise FloatingPointError('Nonfinite objective')
    before=scaler.get_scale()
    scaler.scale(obj).backward()
    scaler.step(opt)
    scaler.update()
    return float(obj.detach()),int(scaler.get_scale()<before)
def epoch_seed(seed,e):
    return int(np.random.SeedSequence([int(seed),int(e),20261215]).generate_state(1)[0])
def batches(ds,p,seed,e,smoke=False):
    s=epoch_seed(seed,e)
    set_seed(s)
    gen=lambda offset:torch.Generator().manual_seed(s+offset)
    sampler=WeightedRandomSampler(torch.as_tensor(p,dtype=torch.double),16 if smoke else len(ds),
                                  replacement=True,generator=gen(1))
    return DataLoader(ds,batch_size=16 if smoke else 128,sampler=sampler,num_workers=0 if smoke else 2,
                      generator=gen(2),pin_memory=torch.cuda.is_available())
def eval_loader(ds):
    return DataLoader(ds,batch_size=256,shuffle=False,num_workers=0,pin_memory=torch.cuda.is_available())
@torch.inference_mode()
def predict(model,dev,loader):
    model.eval()
    result=[]
    for x,_,_ in loader:
        with torch.amp.autocast('cuda',enabled=dev.type=='cuda'):
            logit=model(normalize(x,dev)).float()
        assert torch.isfinite(logit).all()
        result.append(logit.argmax(1).cpu().numpy())
    return np.concatenate(result)
def metrics(df,pred):
    assert pred.shape==(len(df),)
    ys=df.y.to_numpy()
    g=df.group_id.to_numpy()
    cnt=np.bincount(g,minlength=4)
    assert cnt.min()>0
    acc=np.bincount(g,weights=pred==ys,minlength=4)/cnt*100
    return dict(avg=float(np.mean(pred==ys)*100),wga=float(acc.min()),groups=acc.tolist())
def best(history):
    return max(range(len(history)),key=lambda i:(history[i]['wga'],history[i]['avg'],-i))
def smoke(dev,ds):
    for loss in ['CE','FastDRO']:
        r=jobs[jobs.loss==loss].iloc[0]
        state=setup(dev,int(r.seed))
        model,opt,sc=state
        old=model.fc.weight.detach().clone()
        batch=next(iter(batches(ds,dist(r),r.seed,0,True)))
        for _ in range(10):
            val,skip=step(state,dev,batch,loss)
            if not skip:break
        assert not skip and torch.isfinite(model.fc.weight).all() and not torch.equal(old,model.fc.weight)
        with tempfile.TemporaryDirectory(dir=T) as tmp:
            p=Path(tmp)/'smoke.pt'
            save(p,dict(model=model.state_dict(),opt=opt.state_dict(),sc=sc.state_dict()))
            v=read(p)
            model.load_state_dict(v['model'])
            opt.load_state_dict(v['opt'])
            sc.load_state_dict(v['sc'])
            assert torch.equal(model.fc.weight.cpu(),v['model']['fc.weight'])
            del v
        print('Smoke OK',loss,val,flush=True)
        del model,opt,sc,state
def base(part):return W/('WB_P2_part'+str(part))
def marker(row):return dict(job=row.job_id,vector=digest(dist(row).tobytes()),bundle=sha256_file(D/'bundle.json'))
def done(folder,row):
    rec=load(folder/'complete.json')
    assert rec['identity']==marker(row)
    for f,h in rec['files'].items():assert sha256_file(folder/f)==h
    hist=load(folder/'history.json')
    assert len(hist)==100 and [r['epoch'] for r in hist]==list(range(100))
    assert best(hist)==rec['epoch']
    return rec
def restore_part(part):
    root=base(part)
    candidates=[p for p in I.rglob(root.name) if p.is_dir() and (p/'run_lock.json').is_file() and
                load(p/'run_lock.json')['bundle']==sha256_file(D/'bundle.json')]
    if len(candidates)>1:raise ValueError('Mount at most one resume output per part')
    if not candidates:return
    for row in jobs[jobs.part==part].itertuples():
        src=candidates[0]/row.job_id
        out=root/row.job_id
        if not src.is_dir() or (out/'complete.json').exists():continue
        if (src/'complete.json').is_file():
            done(src,row)
            out.mkdir(exist_ok=True)
            for f in ['history.json','best.pt','last.pt','complete.json']:shutil.copyfile(src/f,out/f)
        elif (src/'resume.pt').is_file() and not (out/'resume.pt').exists():
            out.mkdir(exist_ok=True)
            shutil.copyfile(src/'resume.pt',out/'resume.pt')
def cpu_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def fit(row,dev,train,val,va):
    folder=base(row.part)/row.job_id
    folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        done(folder,row)
        return
    rec=folder/'resume.pt'
    start=time.monotonic()
    state=setup(dev,row.seed)
    model,opt,sc=state
    history=[];elapsed=0.;chosen=None
    if rec.is_file():
        saved=read(rec)
        assert saved['identity']==marker(row)
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        sc.load_state_dict(saved['sc'])
        history,chosen,elapsed=saved['history'],saved['chosen'],saved['seconds']
        assert chosen['epoch']==best(history)
        del saved
    resumed=len(history)
    print('Start',row.job_id,'from epoch',resumed,flush=True)
    for e in range(resumed,100):
        model.train()
        values=[step(state,dev,b,row.loss) for b in batches(train,dist(row),row.seed,e)]
        assert len(values)==38
        pred=predict(model,dev,val)
        stats=metrics(va,pred)
        history.append(dict(epoch=e,loss=float(np.mean([v[0] for v in values])),
                       skipped=sum(v[1] for v in values),pred=pred.tolist(),**stats))
        if best(history)==e:chosen=dict(epoch=e,model=cpu_state(model))
        if (e+1)%10==0:
            save(rec,dict(identity=marker(row),model=model.state_dict(),opt=opt.state_dict(),sc=sc.state_dict(),
                 chosen=chosen,history=history,seconds=elapsed+time.monotonic()-start))
            print(row.job_id,e+1,'/100, val WGA',round(stats['wga'],2),'best epoch',chosen['epoch'],flush=True)
    save(folder/'best.pt',chosen)
    save(folder/'last.pt',dict(epoch=99,model=model.state_dict()))
    put(folder/'history.json',history)
    put(folder/'complete.json',dict(identity=marker(row),epoch=best(history),resumed_at=resumed,
        seconds=elapsed+time.monotonic()-start,gpu=torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU',
        files={f:sha256_file(folder/f) for f in ['history.json','best.pt','last.pt']}))
    done(folder,row)
    rec.unlink(missing_ok=True)
def preflight(part):
    tr,va,te=validate()
    assert torch.cuda.device_count()==2,'Select GPU T4 x2'
    gpu=[torch.cuda.get_device_name(i) for i in range(2)]
    assert all('T4' in name for name in gpu),gpu
    root=base(part);root.mkdir(exist_ok=True,parents=True)
    token=sha256_file(D/'bundle.json')
    if (root/"run_lock.json").exists():
        assert load(root/"run_lock.json")["bundle"] == token
    if shutil.disk_usage(W).free<6_000_000_000 and not (root/'run_lock.json').exists():
        raise OSError('Allow at least 6 GB free working space')
    h=check_images()
    ckpt=Path(torch.hub.get_dir())/'checkpoints/resnet50-0676ba61.pth'
    if not ckpt.exists():
        other=next(I.rglob(ckpt.name),None)
        if other:
            ckpt.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(other,ckpt)
        else:torchvision.models.ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True,check_hash=True)
    assert sha256_file(ckpt)==cfg['train']['pretrained_sha256']
    smoke(torch.device('cuda:0'),dataset(tr,True))
    restore_part(part)
    todo=jobs[jobs.part==part].job_id.tolist()
    put(root/'run_lock.json',dict(part=part,bundle=token,gpu=gpu,images=h,python=platform.python_version(),
        torch=str(torch.__version__),cuda=torch.version.cuda,torchvision=str(torchvision.__version__),
        numpy=np.__version__,pandas=pd.__version__,jobs=todo,all_jobs=jobs.job_id.tolist(),protocol=cfg,
        smoke='CE and FastDRO OK',files=load(D/'bundle.json')))
    print('Locked',part,len(todo),'fits. 4795 train, 100 reference, 1099 selection, 5794 test',flush=True)
def train_lane(part,lane):
    tr,va,_=validate()
    assert load(base(part)/'run_lock.json')['bundle']==sha256_file(D/'bundle.json')
    train=dataset(tr,True)
    val=eval_loader(dataset(va))
    for r in jobs[jobs.part==part].iloc[lane::2].itertuples():
        fit(r,torch.device('cuda:0'),train,val,va)
def seal(part):
    _,va,te=validate()
    root=base(part)
    rows=list(jobs[jobs.part==part].itertuples())
    locked={r.job_id:done(root/r.job_id,r) for r in rows}
    put(root/'checkpoint_lock.json',locked)
    dev=torch.device('cuda:0')
    loader=eval_loader(dataset(te))
    model=make_resnet50(dev,2)
    saved=dict(ids=te.img_id.to_numpy())
    for r in rows:
        for which in ['best','last']:
            obj=read(root/r.job_id/(which+'.pt'))
            assert obj['epoch']==(99 if which=='last' else locked[r.job_id]['epoch'])
            model.load_state_dict(obj['model'])
            saved[r.job_id+'_'+which]=predict(model,dev,loader).astype(np.uint8)
            del obj
    np.savez(root/'holdout.npz',**saved)
    name=W/('Waterbirds_P2_part'+str(part)+'_results.zip')
    paths=['run_lock.json','checkpoint_lock.json','holdout.npz']+[r.job_id+'/history.json' for r in rows]
    with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(root/p,p)
        z.writestr('hashes.json',json.dumps({p:sha256_file(root/p) for p in paths}))
        for p in list(load(D/'bundle.json'))+['bundle.json']:
            if p!='notebook_template':z.write(D/p,'protocol/'+p)
    with zipfile.ZipFile(name) as z:assert z.testzip() is None
    print('Part complete. Keep checkpoints and download',name,'for joint analysis.',flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    part=int(sys.argv[2])
    assert part in (1,2)
    torch.set_num_threads(2)
    try:
        if mode=='prepare':preflight(part)
        elif mode=='train':train_lane(part,int(sys.argv[3]))
        elif mode=='seal':seal(part)
        elif mode=='merge':
            from merge import combine
            combine()
        else:raise ValueError(mode)
    except Exception:
        W.mkdir(exist_ok=True,parents=True)
        with (W/('WB_P2_errors_'+str(part)+'.log')).open('a') as f:
            f.write(str(sys.argv[1:])+' '+time.ctime()+'\n')
            traceback.print_exc(file=f)
        raise

