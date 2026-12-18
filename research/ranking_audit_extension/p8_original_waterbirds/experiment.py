from common import *
import os,sys,zipfile,io,time,re
from upstream import compute_sample_weights
import torch,torchvision
from PIL import Image
W=Path(os.getenv('P8_WORK','/kaggle/working'))
I=Path(os.getenv('P8_INPUT','/kaggle/input'))
T=Path(os.getenv('P8_TEMP','/kaggle/temp/P8_cache'))
S=W/'P8_state'
JOBS=[f'{arm}_{seed}' for seed in cfg['seeds'] for arm in 'ABF']
sig=sha(b''.join((D/n).read_bytes() for n in ('frozen.npz','metadata.csv','upstream.py','protocol.json','common.py','experiment.py','train.py','report.py')))
def atomic(path,fn):
    path.parent.mkdir(parents=True,exist_ok=True)
    part=path.with_suffix(path.suffix+'.tmp')
    with part.open('wb') as stream:fn(stream)
    os.replace(part,path)
def get_vectors():
    tr,va,te,ref=splits()
    info=json.loads((D/'diagnostics.json').read_bytes())
    check(sha256_file(D/'upstream.py')==cfg['source_sha256'],'POTER source')
    with np.load(D/'frozen.npz',allow_pickle=False) as z:
        check(np.array_equal(z['ids'],tr.img_id) and np.array_equal(z['ref'],ref.img_id),'row alignment')
        a=compute_sample_weights(z['f'],tr.y,f_power=.1,clip_cap=20).astype('float32')
        check(np.allclose(a,z['A'],rtol=2e-6,atol=0) and sha(z['A'].tobytes())==info['poter_A_sha256'],'weights')
        vec=assignments(z['A'],tr)
        for k,v in vec.items():check(np.array_equal(z[k],v),'permutation '+k)
    return vec
def vector(vec,job):
    arm,seed=job.split('_')
    return vec['B'+seed if arm=='B' else arm]
def counts(pred,rows):
    pred=np.asarray(pred)
    check(pred.shape==(len(rows),) and np.isin(pred,[0,1]).all(),'predictions')
    return np.bincount(rows.g,weights=pred==rows.y.to_numpy(),minlength=4).astype(int).tolist()
def score(c,rows):
    total=np.bincount(rows.g)
    c=np.array(c)
    check(c.shape==(4,) and np.all(c>=0) and np.all(c<=total) and np.array_equal(c,c.astype(int)),'counts')
    return (c/total)*100
def best_epoch(hist,va):
    return int(np.argmax([min(score(h['correct'],va)) for h in hist]))+1
def make_weights():
    name='resnet50-0676ba61.pth'
    dest=Path(torch.hub.get_dir())/'checkpoints'/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        src=next(I.rglob(name),None)
        if src is not None:
            import shutil
            check(sha256_file(src)==cfg['pretrained_sha256'],'attached ImageNet V1 file')
            shutil.copyfile(src,dest)
        else:
            torch.hub.download_url_to_file(torchvision.models.ResNet50_Weights.IMAGENET1K_V1.url,str(dest),hash_prefix=cfg['pretrained_sha256'])
    check(sha256_file(dest)==cfg['pretrained_sha256'],'bad V1 weights')
def prepare():
    from inputs import prepare_input
    tr,va,te,ref=splits()
    T.mkdir(exist_ok=True,parents=True)
    root=prepare_input(I,T,pd.read_csv(D/'metadata.csv').img_filename.tolist())
    verify(root)
    make_weights()
    check(torch.cuda.device_count()>=2,'Select GPU T4 x2 in Kaggle')
    print('Verified official images, V1 and both GPUs.',flush=True)
def checkpoint(job):return S/(job+'.pt')
def result(job):return S/(job+'.json')
def loadpt(p):
    return torch.load(p,map_location='cpu',weights_only=True)
def valid_ck(x,job):
    check(x['sig']==sig and x['job']==job and 1<=x['epoch']==len(x['hist'])<=300,'incompatible checkpoint')
    check(x['best_epoch']==best_epoch(x['hist'],splits()[1]),'best epoch')
def valid_result(r,job):
    check(r['sig']==sig and r['job']==job and len(r['hist'])==300,'incomplete result '+job)
    va=splits()[1]
    check(best_epoch(r['hist'],va)==r['best_epoch'],'selection mismatch')
    check([h['epoch'] for h in r['hist']]==list(range(1,301)),'epoch IDs')
    for endpoint,e in [('selected',r['best_epoch']),('epoch300',300)]:
        check(counts(r[endpoint]['val'],va)==r['hist'][e-1]['correct'],'validation mismatch')
        counts(r[endpoint]['test'],splits()[2])
def state_files():
    return [f for job in JOBS for f in [result(job) if result(job).exists() else checkpoint(job)] if f.exists()]
def restore():
    """Accept the most advanced compatible state per fit. Ignore non-P8 filenames."""
    S.mkdir(exist_ok=True,parents=True)
    sources=sorted(list(I.rglob('P8_WB_resume*.zip'))+list(I.rglob('P8_WB_results*.zip')))
    sources+=sorted({p.parent for p in I.rglob('protocol.json') if (p.parent/'frozen.npz').is_file() and any((p.parent/(j+ext)).is_file() for j in JOBS for ext in ('.pt','.json'))})
    if not sources:sources=sorted(p for p in I.rglob('P8_state') if p.is_dir())
    for src in sources:
        print('Reading',src,flush=True)
        archive=zipfile.ZipFile(src) if src.is_file() else None
        try:
            names=set(archive.namelist()) if archive else {p.name for p in src.iterdir()}
            for job in JOBS:
                r,c=result(job),checkpoint(job)
                if r.name in names:
                    raw=archive.read(r.name) if archive else (src/r.name).read_bytes()
                    rec=json.loads(raw)
                    valid_result(rec,job)
                    if r.exists():
                        old=json.loads(r.read_bytes())
                        check(all(old[k]==rec[k] for k in ('selected','epoch300','best_epoch')),'conflicting duplicate '+job)
                    else:atomic(r,lambda f:f.write(raw))
                elif c.name in names and not r.exists():
                    import shutil
                    tmp=S/(job+'.incoming')
                    with (archive.open(c.name) if archive else (src/c.name).open('rb')) as fh, tmp.open('wb') as out:shutil.copyfileobj(fh,out)
                    x=loadpt(tmp)
                    valid_ck(x,job)
                    if not c.exists() or loadpt(c)['epoch']<x['epoch']:os.replace(tmp,c)
                    else:tmp.unlink()
                    del x
        finally:
            if archive:archive.close()
    for job in JOBS:
        r,c=result(job),checkpoint(job)
        if r.exists():
            valid_result(json.loads(r.read_bytes()),job)
            c.unlink(missing_ok=True)
        elif c.exists():valid_ck(loadpt(c),job)
def pack():
    done=[j for j in JOBS if result(j).exists()]
    print('Completed',len(done),'/15. Remaining:',[j for j in JOBS if j not in done],flush=True)
    tag='results' if len(done)==15 else 'resume'
    target=W/('P8_WB_'+tag+'.zip')
    files=state_files()+[D/n for n in ('diagnostics.json','protocol.json','frozen.npz','metadata.csv','upstream.py','freeze.py','common.py','experiment.py','train.py','report.py','driver.py','inputs.py','README.md')]
    if len(done)==15:
        from report import summarize
        files+=summarize()
    def write(f):
        with zipfile.ZipFile(f,'w',allowZip64=True) as z:
            for p in files:z.write(p,p.name,compress_type=zipfile.ZIP_STORED if p.suffix=='.pt' else zipfile.ZIP_DEFLATED)
    atomic(target,write)
    with zipfile.ZipFile(target) as z:check(z.testzip() is None,'archive integrity')
    if tag=='results':(W/'P8_WB_resume.zip').unlink(missing_ok=True)
    print('Output:',target,'%.1f MB'%(target.stat().st_size/1e6),flush=True)
