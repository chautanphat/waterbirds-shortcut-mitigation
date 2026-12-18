"""One fit on one visible GPU. Epoch-addressed random streams allow exact restart."""
from experiment import *
from upstream import get_transform_cub
from torch.utils.data import DataLoader,WeightedRandomSampler
from functools import lru_cache
import random
class Images:
    def __init__(self,df,training):
        self.paths=[T/'train'/n for n in df.img_filename]
        self.labels=df.y.tolist()
        self.training=training
        self.tf=get_transform_cub('resnet50',training,training,augment_photometric=training)
    def __len__(self):return len(self.paths)
    @lru_cache(maxsize=96)
    def decode(self,i):
        with Image.open(self.paths[i]) as im:return im.convert('RGB')
    def __getitem__(self,item):
        if self.training:
            i,key=item
            torch.random.default_generator.manual_seed(key)
        else:i=item
        return self.tf(self.decode(i)),self.labels[i]
def stream(seed,epoch,kind):
    return int(np.random.SeedSequence([seed,epoch,kind,8]).generate_state(1)[0])
class Draws:
    def __init__(self,w,seed):
        self.w,self.seed=w,seed
    def __len__(self):return len(self.w)
    def __iter__(self):
        gen=torch.Generator().manual_seed(stream(self.seed,self.epoch,1))
        idx=list(WeightedRandomSampler(self.w,len(self.w),replacement=True,generator=gen))
        self.digest=sha(np.array(idx,dtype='<i4').tobytes())
        base=stream(self.seed,self.epoch,2)
        return iter((int(i),base+j) for j,i in enumerate(idx))
def model_for(seed,dev):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    m=torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    m.fc=torch.nn.Linear(m.fc.in_features,2)
    m.to(dev)
    opt=torch.optim.SGD(m.parameters(),lr=1e-5,momentum=.9,weight_decay=1.)
    return m,opt
def step(m,opt,batch,dev):
    x,y=batch
    opt.zero_grad(set_to_none=True)
    loss=torch.nn.functional.cross_entropy(m(x.to(dev,non_blocking=True)),y.to(dev,non_blocking=True),reduction='none').mean()
    loss.backward()
    opt.step()
    return loss.detach()*len(y)
@torch.inference_mode()
def predict(m,loader,dev):
    m.eval()
    logits=torch.cat([m(x.to(dev,non_blocking=True)).float().cpu() for x,_ in loader])
    check(torch.isfinite(logits).all().item(),'nonfinite predictions')
    return logits.argmax(1).tolist()
def cpu_copy(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def train(job,deadline):
    check(job in JOBS,'job')
    arm,s=job.split('_')
    seed=int(s)
    tr,va,te,_=splits()
    w=vector(get_vectors(),job)
    dev=torch.device('cuda:0')
    torch.set_num_threads(1)
    m,opt=model_for(seed,dev)
    draws=Draws(w,seed)
    workers=int(os.getenv('P8_WORKERS','2'))
    loader=DataLoader(Images(tr,True),batch_size=128,sampler=draws,num_workers=workers,persistent_workers=workers>0,pin_memory=True,generator=torch.Generator().manual_seed(seed))
    val=list(DataLoader(Images(va,False),batch_size=128,shuffle=False,num_workers=0))
    meta={'sig':sig,'job':job,'weight_hash':sha(w.tobytes()),'hist':[],'best_epoch':0,'sessions':[]}
    c=checkpoint(job)
    best=None
    if c.exists():
        obj=loadpt(c)
        valid_ck(obj,job)
        check(obj['weight_hash']==meta['weight_hash'],'wrong sampler')
        m.load_state_dict(obj.pop('model'))
        opt.load_state_dict(obj.pop('optimizer'))
        best=obj.pop('best')
        meta=obj
    hist=meta['hist']
    meta['sessions'].append(dict(start=len(hist)+1,torch=str(torch.__version__),torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name(0),workers=workers))
    bestval=min(score(hist[meta['best_epoch']-1]['correct'],va)) if hist else -1
    print(job,'starting after epoch',len(hist),flush=True)
    def save():
        atomic(c,lambda f:torch.save(dict(meta,model=m.state_dict(),optimizer=opt.state_dict(),best=best),f))
    for e in range(len(hist)+1,301):
        t0=time.time()
        draws.epoch=e
        m.train()
        total=torch.zeros((),device=dev)
        for batch in loader:total+=step(m,opt,batch,dev)
        loss=total.item()/len(tr)
        check(np.isfinite(loss),'loss')
        correct=counts(predict(m,val,dev),va)
        wga=float(min(score(correct,va)))
        if wga>bestval:
            bestval=wga
            best=cpu_copy(m)
            meta['best_epoch']=e
        elapsed=time.time()-t0
        hist.append(dict(epoch=e,loss=loss,correct=correct,draws=draws.digest,seconds=elapsed))
        meta['epoch']=e
        stop=time.time()+max(90.,1.6*elapsed)>=deadline
        if e==1 or e%5==0 or stop:
            save()
            print(f'{job} {e}/300   val WGA {wga:.2f}   best {bestval:.2f} @ {meta["best_epoch"]}   {elapsed:.1f}s/epoch   ETA {(300-e)*np.mean([h["seconds"] for h in hist[-10:]])/3600:.2f}h',flush=True)
        if stop:return
    del loader,opt
    check(best_epoch(hist,va)==meta['best_epoch'],'selection')
    print(job,'locked both checkpoints. Saving predictions.',flush=True)
    test=DataLoader(Images(te,False),batch_size=128,shuffle=False,num_workers=workers,pin_memory=True)
    for name in ('epoch300','selected'):
        if name=='selected':m.load_state_dict(best)
        meta[name]=dict(val=predict(m,val,dev),test=predict(m,test,dev))
    valid_result(meta,job)
    atomic(result(job),lambda f:f.write(json.dumps(meta,allow_nan=False).encode()))
    c.unlink(missing_ok=True)
    print(job,'complete',flush=True)
if __name__=='__main__':train(sys.argv[1],float(sys.argv[2]))
