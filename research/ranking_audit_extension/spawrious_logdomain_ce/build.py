from pathlib import Path
import numpy as np,pandas as pd,zipfile,hashlib,io,base64,json,lzma,shutil
D=Path(__file__).resolve().parent
R=D.parents[2]
P=D.parent/'p5a'
S=R/'revision_ot_diagnostics/evidence/spawrious_cpu'
sha=lambda b:hashlib.sha256(b).hexdigest()
def write(f,s):
    (D/f).write_text(s,encoding='utf8',newline='\n')
def read(f):
    return f.read_text(encoding='utf-8-sig')
for f in ('manifest.csv','inventory_receipt.json'):shutil.copyfile(S/f,D/f)
assert sha((D/'manifest.csv').read_bytes())==json.loads(read(D/'inventory_receipt.json'))['manifest_sha256']
u=read(R/'tmp/spawrious_ab_build/inputs.py')
write('inputs.py',u[:u.index('SEEDS =')]+u[u.index('def digest('):u.index('def allocation(')]+u[u.index('def locate('):])
write('historical.py',read(P/'historical.py').split('def chi2_fast_dro_loss')[0])
seeds=list(range(41001,41006))
plan=dict(id='SpawCE_log64_v1',seeds=seeds,pretrained_sha256=json.loads(read(P/'protocol.json'))['pretrained_sha256'],
    features_sha256=sha((D/'features.npy').read_bytes()),features='Native RGB 224, ImageNet normalize, ResNet50 V1 eval avgpool CPU float32. Manifest order train + ot_reference filtered without reordering.',
    training='P4A CE. All layers SGD 1e-5, wd 1, momentum .9, AMP, batch 128, 100 epochs. Resize 256, random resized crop 224 scale .7-1 + flip .5. Eval center crop.',
    rng='B uses default_rng(seed), group ID ascending. F ties by zero-based manifest index. Epoch e=0..99 via SeedSequence([seed,e,20261214]), +1 sampler +2 loader.',
    primary='Selected test WGA. R=B-F, G=A-B, D=R-G in pp, paired t intervals over seeds. Prior R6 results known. Audit and epoch 100 separate.')
write('protocol.json',json.dumps(plan,indent=2))
v=np.load(D/'spaw.npz')
jobs=[];diag=[]
for seed in seeds:
    for arm in 'ABF':
        p=v['B'+str(seed) if arm=='B' else arm]
        jobs.append(dict(part=1,lane=len(jobs)%2,seed=seed,arm=arm,block='SpawCE',loss='CE',job_id=f'{arm}_{seed}',vector=sha(p.astype('<f8').tobytes())))
        for g in range(16):
            q=p[v['g']==g]
            diag.append(dict(seed=seed,arm=arm,group=g,n=len(q),mass=q.sum(),expected_unique=-np.expm1(2000*np.log1p(-q)).sum(),
                 ess=1/(p@p),temperature=float(v['temperature']),tv_to_A=abs(p-v['A']).sum()/2))
pd.DataFrame(jobs).to_csv(D/'matrix.csv',index=False)
pd.DataFrame(diag).to_csv(D/'sampler.csv',index=False)
w=read(P/'worker.py')
def swap(a,b,c):
    global w
    i=w.index(a);j=w.index(b,i)
    w=w[:i]+c+w[j:]
swap('"""P5A.', 'import hashlib','"""Spawrious log-domain CE. Training loop adapted from P4A/P5A."""\n')
swap('chi2_fast_dro_loss,','D=Path(','''make_resnet50,set_seed,sha256_file)
PART=1
DATA='spaw'
N=2000
G=16
NC=4
TAIL=N%128
NB=N//128+1
''')
swap('cfg=json','plan=json','')
swap('mf=pd.read','with np.load',"""mf=pd.read_csv(D/'manifest.csv')
mf['img_id']=np.arange(len(mf))
mf['group_id']=mf.group
""")
swap('from functools import','def normalize(',read(D/'checks.py')+'\n')
swap("    if hasattr(model,'classifier'):",'    x=normalize(x,dev)\n    with torch.amp','')
swap('    obj=per.mean()', '    if not torch.isfinite(obj)',"    assert loss=='CE'\n    obj=per.mean()\n")
swap('            logit=','        assert torch.isfinite(logit)',"            logit=model(normalize(x,dev)).float()\n")
w=w.replace("20261215 if WB else 20261214","20261214").replace("model.classifier[-1] if block=='P4B' else model.fc","model.fc").replace("        if block=='P4B':batch=tuple(torch.cat([x]*8) for x in batch)\n","")
w=w.replace("assert len(queue)==10","assert len(queue)==8-lane").replace("('p5a_'+DATA)","'SpawCE_cache'").replace("P5A","SpawCE").replace("P5_","SPAW_")
swap("        if other:","    assert sha256_file(ckpt)",'''        ckpt.parent.mkdir(exist_ok=True,parents=True)
        if other:
            shutil.copyfile(other,ckpt)
        else:
            for zpath in I.rglob('*.zip'):
                with zipfile.ZipFile(zpath) as z:
                    member=next((m for m in z.namelist() if Path(m).name==ckpt.name),None)
                    if member:
                        data=z.read(member)
                        assert digest(data)==plan['pretrained_sha256']
                        ckpt.write_bytes(data)
                        break
            if not ckpt.exists():
                torchvision.models.ResNet50_Weights.IMAGENET1K_V1.get_state_dict(progress=True,check_hash=True)
''')
swap("    loader=eval_loader(dataset(te))","    model=None;block",'''    audit=mf[mf.split=='validation_audit'].reset_index(drop=True)
    loaders={'test':eval_loader(dataset(te)),'audit':eval_loader(dataset(audit))}
''')
w=w.replace('saved=dict(ids=te.img_id.to_numpy())','saved=dict(test_ids=te.img_id.to_numpy(),audit_ids=audit.img_id.to_numpy())')
w=w.replace("            saved[r.job_id+'_'+which]=predict(model,dev,loader).astype(np.uint8)","            for name,loader in loaders.items():\n                saved[name+'_'+r.job_id+'_'+which]=predict(model,dev,loader).astype(np.uint8)")
write('worker.py',w)
files=['PROTOCOL.md','manifest.csv','inventory_receipt.json','matrix.csv','protocol.json','sampler.csv','solver.csv','spaw.npz','historical.py','inputs.py','solve.py','worker.py','analyze.py']
for f in files:
    if f.endswith('.py'):compile(read(D/f),f,'exec')
write('bundle.json',json.dumps({f:sha((D/f).read_bytes()) for f in files},indent=2))
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as z:
    for f in files+['bundle.json']:z.writestr(zipfile.ZipInfo(f),(D/f).read_bytes())
packed=lzma.compress(buf.getvalue())
token=sha((D/'bundle.json').read_bytes())

