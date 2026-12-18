"""P4ABC worker. Two independent processes with one visible T4 each."""
import hashlib, json, sys, os, shutil, time, tempfile, zipfile, traceback, platform
from pathlib import Path
import numpy as np, pandas as pd, torch, torchvision
from torch.utils.data import DataLoader,WeightedRandomSampler
from historical import (AdaptiveRamDataset,build_tensor_train_transform,normalize_u8_batch,
                        chi2_fast_dro_loss,make_resnet50,set_seed,sha256_file)
PART=int(sys.argv[2]) if __name__=='__main__' else int(os.getenv('P4_PART','1'))
WB=PART==4
if WB:from wb_input import prepare_input
else:from nico_input import prepare_input
DATA='wb' if WB else 'nico'
N=4795 if WB else 5400
G=4 if WB else 36
TAIL=N%128
NB=N//128+1
NC=2 if WB else 6
D=Path(__file__).resolve().parent
cfg=json.loads((D/(DATA+'.json')).read_text())
plan=json.loads((D/'protocol.json').read_text())
jobs=pd.read_csv(D/'matrix.csv')
mf=pd.read_csv(D/(DATA+'.csv'))
with np.load(D/(DATA+'.npz'),allow_pickle=False) as ar:vec={k:ar[k] for k in ar.files}
W=Path(os.getenv('P4_WORK','/kaggle/working'))
I=Path(os.getenv('P4_INPUT','/kaggle/input'))
T=Path(os.getenv('P4_TEMP','/kaggle/temp'))/('p4abc_'+DATA)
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
    if WB:return [mf[mf.split_name==k].reset_index(drop=True) for k in ('train','selection','test')]
    return [mf[(mf.split_name==k)&~mf.img_id.isin(cfg['excluded'])].reset_index(drop=True)
            for k in ('train','val_select','test')]
def validate():
    if not __debug__:raise RuntimeError('Assertions required')
    for fn,h in load(D/'bundle.json').items():assert sha256_file(D/fn)==h,fn
    tr,va,te=splits()
    assert len(mf)==mf.img_id.nunique()==(11788 if WB else 7920)
    assert [len(x) for x in (tr,va,te)]==([4795,1099,5794] if WB else [5400,358,1792])
    assert all(x.group_id.nunique()==G for x in (tr,va,te))
    assert np.array_equal(tr.img_id,vec['ids']) and np.array_equal(tr.group_id,vec['g'])
    assert len(jobs)==jobs.job_id.nunique()==60 and jobs.groupby('part').size().tolist()==[15]*4
    assert set(jobs.job_id)=={f'{block}_{loss}_{arm}_{seed}' for block in ('P4A','P4B','P4C')
      for loss in (['CE','FastDRO'] if block=='P4A' else ['CE']) for arm in 'ABF' for seed in plan['seeds']}
    own=jobs[(jobs.block=='P4C')==WB]
    assert (own.part.eq(4)==WB).all()
    p=vec['A']
    from scipy.stats import rankdata
    if WB:
        for key in ('train','reference','selection','test'):
            assert mf[mf.split_name==key].groupby('group_id').size().reindex(range(4),fill_value=0).tolist()==cfg['split'][key]
        old=vec['original'];g=vec['g']
        u=(np.bincount(g,weights=old)/np.bincount(g))[g]
        np.testing.assert_allclose(p,u+plan['s']*(old-u),rtol=0,atol=1e-14)
    else:
        active=pd.read_csv(D/'active.csv')
        for x in (tr,va,te):
            assert np.array_equal(active.loc[active.split_name==x.split_name.iloc[0],'img_id'],x.img_id)
        assert active.omit_in_unique_sensitivity.sum()==4
    for k in range(G):
        ix=np.flatnonzero(vec['g']==k)
        if not WB:np.testing.assert_allclose(vec['quantile'][ix],(rankdata(p[ix])-.5)/len(ix),atol=1e-12,rtol=0)
        order=ix[np.lexsort((vec['ids'][ix],p[ix]))]
        np.testing.assert_array_equal(vec['F'][order],p[order[::-1]])
        for seed in plan['seeds']:
            assert np.array_equal(np.sort(vec['B'+str(seed)][ix]),p[order])
    for row in own.itertuples():
        assert row.job_id==f'{row.block}_{row.loss}_{row.arm}_{row.seed}'
        v=dist(row)
        assert np.all(np.isfinite(v)) and v.min()>0 and digest(v.tobytes())==row.vector
        np.testing.assert_allclose(np.bincount(tr.y,weights=v),np.ones(NC)/NC,rtol=0,atol=1e-12)
        assert abs(1/(v@v)-(2393.031240875912 if WB else 1238.4))<1e-5
    return tr,va,te

class Indexed(AdaptiveRamDataset):
    def __getitem__(self,i):
        x,y,_=super().__getitem__(i)
        return x,y,i
def check_images():
    from PIL import Image
    col='img_filename' if WB else 'img_path'
    root=prepare_input(I,T,mf[col].tolist())
    tab=mf.sort_values('img_id').copy()
    hashes=[sha256_file(root/path) for path in tab[col]]
    h=digest('\n'.join(hashes).encode())
    if h!=cfg['images_sha256']:raise ValueError('Image checksum mismatch. Use original '+DATA+' images.')
    if WB:
        assert len(set(hashes))==11788
        return h
    pixels=[]
    for path in tab[col]:
        with Image.open(root/path) as im:
            rgb=im.convert('RGB')
            pixels.append(digest(str(rgb.size).encode()+rgb.tobytes()))
    assert digest('\n'.join(pixels).encode())==cfg['pixel_hash']
    for keys in [hashes,pixels]:
        tab['key']=keys
        sub=tab[~tab.img_id.isin(cfg['excluded'])&((tab.split_name!='val_ref')|(tab.role=='C'))]
        assert sub.groupby('key').split_name.nunique().max()==1
        assert sub[sub.split_name=='test'].key.nunique()==1788
    return h
def dataset(df,train=False):
    return Indexed([str(images/p) for p in df['img_filename' if WB else 'img_path']],df.y,df.group_id,df.img_id,
                 is_train=train,tfm=build_tensor_train_transform(True) if train else None)
def make_model(dev,block):
    if block!='P4B':return make_resnet50(dev,NC)
    model=torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    model.classifier[-1]=torch.nn.Linear(model.classifier[-1].in_features,NC)
    return model.to(device=dev,memory_format=torch.channels_last)
def setup(dev,seed,block):
    set_seed(int(seed))
    model=make_model(dev,block)
    if block=='P4B':
        opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.05)
    else:opt=torch.optim.SGD(model.parameters(),lr=1e-5,momentum=.9,weight_decay=1.)
    scaler=torch.amp.GradScaler('cuda',enabled=dev.type=='cuda')
    return model,opt,scaler
def normalize(x,dev):
    return normalize_u8_batch(x.to(dev,non_blocking=True),*[
        torch.tensor(v,device=dev).view(1,3,1,1) for v in [[.485,.456,.406],[.229,.224,.225]]])
def step(state,dev,batch,loss):
    model,opt,scaler=state
    x,y,idx=batch
    opt.zero_grad(set_to_none=True)
    if hasattr(model,'classifier'):
        before=scaler.get_scale()
        losses=[]
        for xx,yy in zip(x.split(64),y.split(64)):
            inp=normalize(xx,dev).contiguous(memory_format=torch.channels_last)
            with torch.amp.autocast('cuda',enabled=dev.type=='cuda'):
                logits=model(inp)
            per=torch.nn.functional.cross_entropy(logits.float(),yy.to(dev),reduction='none')
            scaler.scale(per.sum()/len(y)).backward()
            losses.append(per.detach())
        vals=torch.cat(losses)
        if not torch.isfinite(vals).all():raise FloatingPointError('ConvNeXt loss')
        scaler.step(opt);scaler.update()
        return float(vals.mean()),int(scaler.get_scale()<before),idx.to(torch.int16),vals.cpu(),torch.full((len(y),),1./len(y))
    x=normalize(x,dev)
    with torch.amp.autocast('cuda',enabled=dev.type=='cuda'):
        logits=model(x)
    per=torch.nn.functional.cross_entropy(logits.float(),y.to(dev),reduction='none')
    # Read the actual coefficients at the loss node, before SGD. No second backward call.
    per.retain_grad()
    obj=per.mean() if loss=='CE' else chi2_fast_dro_loss(per,.5)[0]
    if not torch.isfinite(obj):raise FloatingPointError('Nonfinite objective')
    before=scaler.get_scale()
    scaler.scale(obj).backward()
    v=per.grad.detach()/before
    scaler.step(opt)
    scaler.update()
    return (float(obj.detach()),int(scaler.get_scale()<before),
            idx.to(torch.int16),per.detach().cpu(),v.cpu())
def epoch_seed(seed,e):
    return int(np.random.SeedSequence([int(seed),int(e),20261215 if WB else 20261214]).generate_state(1)[0])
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
            logit=(torch.cat([model(normalize(xx,dev).contiguous(memory_format=torch.channels_last)) for xx in x.split(64)]) if hasattr(model,'classifier') else model(normalize(x,dev))).float()
        assert torch.isfinite(logit).all()
        result.append(logit.argmax(1).cpu().numpy())
    return np.concatenate(result)
def metrics(df,pred):
    assert pred.shape==(len(df),)
    ys=df.y.to_numpy()
    g=df.group_id.to_numpy()
    cnt=np.bincount(g,minlength=G)
    assert cnt.min()>0
    acc=np.bincount(g,weights=pred==ys,minlength=G)/cnt*100
    return dict(avg=float(np.mean(pred==ys)*100),wga=float(acc.min()),groups=acc.tolist())
def best(history):
    return max(range(len(history)),key=lambda i:(history[i]['wga'],history[i]['avg'],-i))
def smoke(dev,ds):
    for block,loss in ([('P4C','CE')] if WB else [('P4A','CE'),('P4A','FastDRO'),('P4B','CE')]):
        r=jobs[(jobs.loss==loss)&(jobs.block==block)].iloc[0]
        state=setup(dev,int(r.seed),block)
        model,opt,sc=state
        head=model.classifier[-1] if block=='P4B' else model.fc
        old=head.weight.detach().clone()
        batch=next(iter(batches(ds,dist(r),r.seed,0,True)))
        if block=='P4B':batch=tuple(torch.cat([x]*8) for x in batch)
        for _ in range(12):
            val,skip,_,_,v=step(state,dev,batch,loss)
            check_v(v.numpy()[None,:],loss)
            if not skip:break
        assert not skip and torch.isfinite(head.weight).all() and not torch.equal(old,head.weight)
        with tempfile.TemporaryDirectory(dir=T) as tmp:
            p=Path(tmp)/'smoke.pt'
            save(p,dict(model=model.state_dict(),opt=opt.state_dict(),sc=sc.state_dict()))
            v=read(p)
            model.load_state_dict(v['model'])
            opt.load_state_dict(v['opt'])
            sc.load_state_dict(v['sc'])
            del v
        print('Smoke OK',block,loss,val,flush=True)
        del head,model,opt,sc,state
def check_v(v,loss):
    assert np.isfinite(v).all() and v.min()>=-1e-7
    assert np.max(np.abs(v.sum(-1)-1))<2e-5
    assert np.max((v.shape[-1]*np.square(v).sum(-1)-1)/2)<=.50005
    if loss=='CE':assert np.max(np.abs(v-1/v.shape[-1]))<1e-7
def check_trace(idx,v,losses,skip,loss,hist):
    n=len(hist)
    assert idx.shape==v.shape==losses.shape==(n,N) and skip.shape==(n,NB)
    assert idx.min()>=0 and idx.max()<N and skip.dtype==np.bool_
    assert np.isfinite(losses).all() and losses.min()>=0
    assert skip.sum(1).tolist()==[h['skipped'] for h in hist]
    for x in [v[:,:-TAIL].reshape(-1,128),v[:,-TAIL:]]:check_v(x,loss)
    objective=np.add.reduceat(v.astype(float)*losses,np.arange(0,N,128),axis=1).mean(1)
    assert np.allclose(objective,[h['loss'] for h in hist],atol=1e-5,rtol=1e-5)
def capture(values):
    assert len(values)==NB and [len(b[2]) for b in values]==[128]*(NB-1)+[TAIL]
    return dict(idx=torch.cat([b[2] for b in values]),loss=torch.cat([b[3] for b in values]),
        v=torch.cat([b[4] for b in values]),skip=torch.tensor([bool(b[1]) for b in values]))
def pack(trace):
    return {k:torch.stack([entry[k] for entry in trace]).numpy() for k in trace[0]}
STAGES={'e100':100}
def base(part):return W/('P4ABC_part'+str(part))
def marker(row):return dict(job=row.job_id,vector=digest(dist(row).tobytes()),bundle=sha256_file(D/'bundle.json'))
def done(folder,row):
    rec=load(folder/'complete.json')
    assert rec['identity']==marker(row)
    assert set(rec['files'])=={'history.json','trace.npz','best.pt',*(k+'.pt' for k in STAGES)}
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
        if out.exists() or not src.is_dir():continue
        if (src/'complete.json').is_file():
            done(src,row)
            out.mkdir()
            for f in ['complete.json',*load(src/'complete.json')['files']]:shutil.copyfile(src/f,out/f)
        elif (src/'resume.pt').is_file():
            out.mkdir()
            for tag in STAGES:
                f=tag+'.pt'
                if (src/f).is_file():shutil.copyfile(src/f,out/f)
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
    state=setup(dev,row.seed,row.block)
    model,opt,sc=state
    history=[];elapsed=0.;chosen=None;trace=[];fixed={}
    if rec.is_file():
        saved=read(rec)
        assert saved['identity']==marker(row)
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        sc.load_state_dict(saved['sc'])
        history,chosen,elapsed=saved['history'],saved['chosen'],saved['seconds']
        assert chosen['epoch']==best(history)
        trace=saved['trace'];fixed=saved['fixed']
        assert len(trace)==len(history)
        assert set(fixed)=={k+'.pt' for k,n in STAGES.items() if n<=len(history)}
        for f,h in fixed.items():assert sha256_file(folder/f)==h
        del saved
    resumed=len(history)
    print('Start',row.job_id,'from epoch',resumed,flush=True)
    for e in range(resumed,100):
        model.train()
        values=[step(state,dev,b,row.loss) for b in batches(train,dist(row),row.seed,e)]
        if all(x[1] for x in values):raise FloatingPointError('All updates skipped in epoch')
        trace.append(capture(values))
        check_v(trace[-1]['v'][:-TAIL].numpy().reshape(-1,128),row.loss)
        check_v(trace[-1]['v'][-TAIL:].numpy()[None,:],row.loss)
        if e+1 in STAGES.values():
            fn=f'e{e+1:03d}.pt'
            save(folder/fn,dict(epoch=e,model=model.state_dict()))
            fixed[fn]=sha256_file(folder/fn)
        pred=predict(model,dev,val)
        stats=metrics(va,pred)
        history.append(dict(epoch=e,loss=float(np.mean([v[0] for v in values])),
                       skipped=sum(v[1] for v in values),pred=pred.tolist(),**stats))
        if best(history)==e:chosen=dict(epoch=e,model=cpu_state(model))
        if e==1:
            print(row.job_id,'early estimate (minutes per fit)',round((time.monotonic()-start)*50/60,1),flush=True)
        if (e+1)%10==0:
            save(rec,dict(identity=marker(row),model=model.state_dict(),opt=opt.state_dict(),sc=sc.state_dict(),
                 chosen=chosen,history=history,trace=trace,fixed=fixed,seconds=elapsed+time.monotonic()-start))
            print(row.job_id,e+1,'/100, val WGA',round(stats['wga'],2),'best epoch',chosen['epoch']+1,'fit ETA (min)',round((time.monotonic()-start)*(99-e)/((e+1-resumed)*60),1),flush=True)
    save(folder/'best.pt',chosen)
    arrays=pack(trace)
    check_trace(arrays['idx'],arrays['v'],arrays['loss'],arrays['skip'],row.loss,history)
    gen_p=torch.as_tensor(dist(row),dtype=torch.double)
    for e in range(100):
        gen=torch.Generator().manual_seed(epoch_seed(row.seed,e)+1)
        replay=torch.multinomial(gen_p,len(train),True,generator=gen)
        assert np.array_equal(replay.numpy(),arrays['idx'][e])
    np.savez(folder/'trace.npz',**arrays)
    put(folder/'history.json',history)
    put(folder/'complete.json',dict(identity=marker(row),epoch=best(history),resumed_at=resumed,
        seconds=elapsed+time.monotonic()-start,gpu=torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU',
        files={f:sha256_file(folder/f) for f in ['history.json','trace.npz','best.pt',*fixed]}))
    done(folder,row)
    rec.unlink(missing_ok=True)
def preflight(part):
    tr,va,te=validate()
    assert torch.cuda.device_count()==2,'Select GPU T4 x2'
    gpu=[torch.cuda.get_device_name(i) for i in range(2)]
    assert all('T4' in name for name in gpu),gpu
    root=base(part);root.mkdir(exist_ok=True,parents=True)
    token=sha256_file(D/'bundle.json')
    if (root/'run_lock.json').exists():assert load(root/'run_lock.json')['bundle']==token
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
    assert sha256_file(ckpt)==plan['pretrained_sha256']
    weights={ckpt.name:sha256_file(ckpt)}
    if not WB:
        name='convnext_tiny-983f1562.pth'
        ck=ckpt.parent/name
        if not ck.exists():
            offline=next(I.rglob(name),None)
            if offline:shutil.copyfile(offline,ck)
            else:torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1.get_state_dict(progress=True,check_hash=True)
        weights[name]=sha256_file(ck)
        assert weights[name].startswith('983f1562')
    smoke(torch.device('cuda:0'),dataset(tr,True))
    restore_part(part)
    todo=jobs[jobs.part==part].job_id.tolist()
    put(root/'run_lock.json',dict(part=part,bundle=token,gpu=gpu,images=h,python=platform.python_version(),
        torch=str(torch.__version__),cuda=torch.version.cuda,torchvision=str(torchvision.__version__),
        numpy=np.__version__,pandas=pd.__version__,jobs=todo,all_jobs=jobs.job_id.tolist(),protocol=plan,weights=weights,
        smoke='OK',files=load(D/'bundle.json')))
    print('Locked',part,len(todo),'fits.',len(tr),'train',len(va),'selection',len(te),'test',flush=True)
def train_lane(part,lane):
    tr,va,_=validate()
    assert load(base(part)/'run_lock.json')['bundle']==sha256_file(D/'bundle.json')
    train=dataset(tr,True)
    val=eval_loader(dataset(va))
    queue=list(jobs[(jobs.part==part)&(jobs.lane==lane)].itertuples())
    assert len(queue)==(8 if lane==0 else 7)
    print('GPU',lane,'queue:',[r.job_id for r in queue],flush=True)
    t0=time.monotonic()
    for n,r in enumerate(queue,1):
        fit(r,torch.device('cuda:0'),train,val,va)
        mins=(time.monotonic()-t0)/60
        print(f'GPU {lane}: {n}/{len(queue)} fits done in {mins:.1f} min',flush=True)
def seal(part):
    _,va,te=validate()
    root=base(part)
    rows=list(jobs[jobs.part==part].itertuples())
    locked={r.job_id:done(root/r.job_id,r) for r in rows}
    put(root/'checkpoint_lock.json',locked)
    dev=torch.device('cuda:0')
    loader=eval_loader(dataset(te))
    model=None;block=None
    saved=dict(ids=te.img_id.to_numpy())
    for r in rows:
        if block!=r.block:
            del model
            model=make_model(dev,r.block)
            block=r.block
        print('Saving holdout predictions for',r.job_id,flush=True)
        for which in ['selected',*STAGES]:
            obj=read(root/r.job_id/('best.pt' if which=='selected' else which+'.pt'))
            assert obj['epoch']==(locked[r.job_id]['epoch'] if which=='selected' else STAGES[which]-1)
            model.load_state_dict(obj['model'])
            saved[r.job_id+'_'+which]=predict(model,dev,loader).astype(np.uint8)
            del obj
    np.savez(root/'holdout.npz',**saved)
    name=W/('P4ABC_part'+str(part)+'_results.zip')
    paths=['run_lock.json','checkpoint_lock.json','holdout.npz']+[r.job_id+'/'+f for r in rows for f in ('history.json','trace.npz')]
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
    assert part in (1,2,3,4) and PART==part
    torch.set_num_threads(2)
    try:
        if mode=='prepare':preflight(part)
        elif mode=='train':train_lane(part,int(sys.argv[3]))
        elif mode=='seal':seal(part)
        elif mode=='merge':
            from merge import combine
            combine(D,I,W)
        else:raise ValueError(mode)
    except Exception:
        W.mkdir(exist_ok=True,parents=True)
        with (W/('P4ABC_errors_'+str(part)+'.log')).open('a') as f:
            f.write(str(sys.argv[1:])+' '+time.ctime()+'\n')
            traceback.print_exc(file=f)
        raise
