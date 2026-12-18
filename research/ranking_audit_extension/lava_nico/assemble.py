from pathlib import Path
import numpy as np,pandas as pd,hashlib,shutil,json,io,zipfile,lzma,base64
D=Path(__file__).resolve().parent
P=D.parent/'p5a'
S=D/'payload'
S.mkdir(exist_ok=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def write(name,s):
    (S/name).write_bytes(s.encode('utf-8'))
def out(name,d):write(name,json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False))
for f in ['nico.csv','nico.json','active.csv','nico_input.py','kaggle_inputs.py']:
    shutil.copyfile(P/f,S/f)
for f in ['nico.npz','group_diagnostics.csv','score_info.json','score.py','analyze.py']:
    shutil.copyfile(D/f,S/f)
write('historical.py',(P/'historical.py').read_text('utf8').split('def chi2_fast_dro_loss')[0])
info=json.loads((S/'score_info.json').read_text())
plan=dict(id='NICO_LAVA_ABF_v1',seeds=list(range(41001,41006)),epochs=100,save_every=5,reference=300,
    pretrained_sha256=info['features']['weights'],
    source='Just et al. LAVA, ICLR 2023, https://arxiv.org/abs/2305.00054, Eq 1 and Eq 3',
    scores='Precomputed from frozen ImageNet1K-V1 ResNet50 features. Global LAVA, Euclidean d divided by mean distance, c=1, exact conditional W1, outer Sinkhorn eps=.1, uniform empirical marginals, negative calibrated source gradient. Train and conflicting ref only.',
    weighting='Adaptation to resampling: class median/MAD of LAVA values, shared temperature calibrated to rho=.43, softmax * n_class, cap 20, normalize each class to 1/6. No POTER weights enter A/B/F.',
    controls='A original LAVA probabilities. B PCG64 SeedSequence([92001,seed]) shuffled once per group in group ID order. F reverse after sorting (probability,img_id) in each group.',
    train='Same B2 RN50 V1 100 epochs as P4A. CE, SGD 1e-5 momentum .9 weight decay 1, batch 128 AMP. Epoch-specific deterministic sampling and loader seeds. CUDA numerical results may differ slightly.',
    select='Max val WGA, then val micro, then earliest. Freeze all 15 selections before scoring held-out test. Main selected WGA. Also macro group accuracy, micro, epoch 100, unique-photo sensitivity.',
    inference='Within each seed R=B-F, G=A-B, D=R-G. Descriptive paired t intervals 95% df 4 conditional on data and protocol.')
out('protocol.json',plan)
v=np.load(S/'nico.npz',allow_pickle=False)
jobs=[]
for seed in plan['seeds']:
    for arm in 'ABF':
        key=arm+str(seed) if arm=='B' else arm
        jobs.append(dict(part=1,lane=len(jobs)%2,job_id=f'{arm}_{seed}',block='LAVA',arm=arm,loss='CE',seed=seed,vector=sha(v[key].tobytes())))
pd.DataFrame(jobs).to_csv(S/'matrix.csv',index=False,lineterminator='\n')
old=(P/'worker.py').read_text('utf8')
def cut(a,b):return old[old.index(a):old.index(b)]
src=old[:old.index("from functools import lru_cache")].replace('P5A. Training and checkpoint code inherited from P4A.', 'NICO++ B2 LAVA audit. P4A CE recipe.').replace('chi2_fast_dro_loss,','').replace('P5_','LAVA_').replace('p5a_','lava_v1_')
src+=cut('def splits():','    assert len(jobs)==')
src+=(D/'validate.inc').read_text('utf8')
src+=cut('class Indexed','def make_model')
src+='''def make_model(dev,block):
    return make_resnet50(dev,NC)
def setup(dev,seed,block):
    set_seed(int(seed))
    model=make_model(dev,block)
    opt=torch.optim.SGD(model.parameters(),lr=1e-5,momentum=.9,weight_decay=1.)
    return model,opt,torch.amp.GradScaler('cuda',enabled=dev.type=='cuda')
'''
src+=cut('def normalize(x,dev):',"    if hasattr(model,'classifier'):")
src+=cut('    x=normalize(x,dev)\n    with torch.amp.autocast','def smoke(dev,ds):').replace("obj=per.mean() if loss=='CE' else chi2_fast_dro_loss(per,.5)[0]","obj=per.mean()")
src+=cut('def smoke(dev,ds):','def restore_part(part):').replace('P5A_runs','NICO_LAVA_runs').replace('P5A','LAVA')
src+=(D/'resume.inc').read_text('utf8')
src+=cut('def cpu_state(model):','if __name__')
src=src.replace('P5A_runs','NICO_LAVA_runs').replace('P5A_tables','NICO_LAVA_tables').replace('P5A_results.zip','NICO_LAVA_results.zip')
src=src.replace('if (e+1)%10==0:',"if (e+1)%plan['save_every']==0 or stopping():")
src=src.replace('            save(rec,dict(identity','            checkpoint(rec,dict(identity')
src=src.replace("    save(folder/'best.pt',chosen)","            if stopping() and e<99:\n                print('Paused after saving',row.job_id,e+1,flush=True)\n                return False\n    save(folder/'best.pt',chosen)")
src=src.replace('    rec.unlink(missing_ok=True)',"    rec.unlink(missing_ok=True)\n    (folder/'previous.pt').unlink(missing_ok=True)\n    return True")
src=src.replace('if shutil.disk_usage(W).free<6_000_000_000 and not (root/','if shutil.disk_usage(W).free<6_000_000_000 and not (root/')
src=src.replace('    h=check_images()',"""    restore_part(part)
    h=check_images()""").replace("    restore_part(part)\n    todo=", "    todo=")
src=src.replace("    assert len(queue)==10","    assert len(queue)==(8 if lane==0 else 7)")
src=src.replace('        fit(r,torch.device',"""        if stopping():break
        if (base(part)/r.job_id/'complete.json').exists():
            done(base(part)/r.job_id,r)
            print('Verified, skip',r.job_id,flush=True)
            continue
        if fit(r,torch.device""").replace("'cuda:0'),train,val,va)\n","'cuda:0'),train,val,va) is False:break\n")
src=src.replace('    train=dataset(tr,True)',"""    if all((base(part)/r.job_id/'complete.json').exists() for r in jobs[jobs.lane==lane].itertuples()):
        print('Lane',lane,'already complete');return
    train=dataset(tr,True)""")
src=src.replace("    dev=torch.device('cuda:0')\n    loader", "    dev=torch.device('cuda:0')\n    loader")
src=src.replace("    name=W/'NICO_LAVA_results.zip'", "    name=W/'NICO_LAVA_results.tmp'")
src=src.replace("    print('Done. Download',name,flush=True)","    name.replace(W/'NICO_LAVA_results.zip')\n    print('Done. Download NICO_LAVA_results.zip',flush=True)")
src+=old[old.index("if __name__"):].replace('P5A_errors','NICO_LAVA_errors')
src=src.replace("    mode=sys.argv[1]","""    import signal,fcntl
    mode=sys.argv[1]
    if mode=='train':
        handle=(T/('gpu_'+sys.argv[3]+'.lock')).open('a')
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def halt(*_):
            (W/'NICO_LAVA_STOP').touch()
        signal.signal(signal.SIGTERM,halt)
        signal.signal(signal.SIGINT,halt)""")
src=src.replace("    if block!='P4B':return make_resnet50(dev,NC)","    return make_resnet50(dev,NC)")
src=src.replace("logit=(torch.cat([model(normalize(xx,dev).contiguous(memory_format=torch.channels_last)) for xx in x.split(64)]) if hasattr(model,'classifier') else model(normalize(x,dev))).float()","logit=model(normalize(x,dev)).float()")
src=src.replace("head=model.classifier[-1] if block=='P4B' else model.fc","head=model.fc").replace("        if block=='P4B':batch=tuple(torch.cat([x]*8) for x in batch)\n","")
src=src.replace("    print('Start',row.job_id","    print('Start',row.job_id")
compile(src,'worker.py','exec')
write('worker.py',src)
files=['nico.csv','nico.json','active.csv','nico_input.py','kaggle_inputs.py','nico.npz','group_diagnostics.csv','score_info.json','score.py','analyze.py','historical.py','protocol.json','matrix.csv','worker.py']
for fn in files:
    if fn.endswith('.py'):compile((S/fn).read_bytes(),fn,'exec')
out('bundle.json',{f:sha((S/f).read_bytes()) for f in files})
print('Worker ready',sha((S/'bundle.json').read_bytes()))
if (D/'notebook.py').exists():exec((D/'notebook.py').read_text(encoding='utf8'))
