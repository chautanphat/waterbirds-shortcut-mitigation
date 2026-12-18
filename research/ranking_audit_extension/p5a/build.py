"""Build the P5A extension from the frozen P4 archive. No optimization of shuffles."""
from pathlib import Path
import numpy as np, pandas as pd
import json,zipfile,io,hashlib,shutil,base64,lzma,sys
D=Path(__file__).resolve().parent
P=D.parent/'p4abc'
J=D.parent/'p4abc_results/P4ABC_joint'
raw=D.parents[2]/'tmp/p4abc_1215'
sha=lambda b:hashlib.sha256(b).hexdigest()
def put(name,d): (D/name).write_text(json.dumps(d,indent=2),encoding='utf8')
def cut(s,start,stop,rep=''):
    i=s.index(start); j=s.index(stop,i)
    return s[:i]+rep+s[j:]
p4=json.loads((P/'protocol.json').read_bytes())
for name,h in json.loads((P/'bundle.json').read_bytes()).items(): assert sha((P/name).read_bytes())==h
for name in ['nico.csv','nico.json','active.csv','nico_input.py','kaggle_inputs.py','historical.py','nico.npz']:
    shutil.copyfile(P/name,D/name)
seeds=p4['seeds']
plan=dict(id='P5A-NICO-v1',seeds=seeds,pretrained_sha256=p4['pretrained_sha256'],
    design='Nested. Each of five training seeds has four new independent fixed shuffles and its own historical shuffle. The 20 additional runs are ResNet50 CE only.',
    rng='PCG64 SeedSequence([51501,seed,rep]) per new permutation, rep 1..4. Shuffle the final P4A probabilities independently inside each of 36 groups in ascending ID order. Keep P4 training streams.',
    train='P4A ResNet50 V1 SGD CE lr 1e-5 wd 1 momentum .9 AMP batch 128, 100 epochs, ESS/Emax .43.',
    selection='Per fit max validation WGA, then validation micro, then earliest. Lock 20 fits before scoring test. First through last epochs shown as 1..100 in summary.',
    primary='Sensitivity of P4A. First average five B WGA values WITHIN seed. Compute R=B-F, G=A-B, D=2B-A-F. Report mean and two-sided paired Student 95% intervals over 5 seeds (df 4). Check lower bound R>0 then D>0 at selected primary. Report G either way.',
    checks='Also report four new B only, historical B only, difference from historical B, epoch 100, 1788 unique and within-seed shuffle spread. No selection among permutations. P4 outcomes were previously known. No independent replication of A/F.',
    source_bundle=sha((P/'bundle.json').read_bytes()))
put('protocol.json',plan)
n=np.load(P/'nico.npz');g=n['g'];p=n['A']
old=pd.read_csv(P/'matrix.csv').query("block=='P4A' and loss=='CE'").copy()
te=pd.read_csv(P/'active.csv').query("split_name=='test'").reset_index(drop=True)
met=pd.read_csv(J/'metrics.csv').query("block=='P4A' and loss=='CE' and test=='primary'")
pred={'ids':te.img_id.to_numpy()}
assert len(old)==15 and len(met)==30
sources=pd.read_csv(J/'sources.csv').query("part<=3");sources.to_csv(D/'sources.csv',index=False)
for source in sources.itertuples():
    path=raw/source.file
    assert sha(path.read_bytes())==source.sha256
    with zipfile.ZipFile(path) as z:
        lock=json.loads(z.read('run_lock.json'));assert lock['bundle']==plan['source_bundle']
        f=np.load(io.BytesIO(z.read('holdout.npz')))
        np.testing.assert_array_equal(pred['ids'],f['ids'])
        for row in old[old.part==source.part].itertuples():
            assert row.vector==sha(n['B'+str(row.seed) if row.arm=='B' else row.arm].tobytes())
            hist=json.loads(z.read(row.job_id+'/history.json'))
            ix=max(range(100),key=lambda i:(hist[i]['wga'],hist[i]['avg'],-i))
            for stage in ['selected','e100']:
                key=row.job_id+'_'+stage;pred[key]=f[key]
                m=met[(met.job==row.job_id)&(met.stage==stage)].iloc[0]
                assert int(m.epoch)==(ix+1 if stage=='selected' else 100)
                gg=te.group_id.values;ok=pred[key]==te.y.values
                np.testing.assert_allclose(100*np.bincount(gg,weights=ok)/np.bincount(gg),json.loads(m.acc))
assert len(pred)==31
np.savez_compressed(D/'baseline.npz',**pred)
met[['job','stage','epoch','wga','avg']].to_csv(D/'baseline.csv',index=False)
jobs=[]
for rep in range(1,5):
    for i,seed in enumerate(seeds):
        rng=np.random.default_rng([51501,seed,rep])
        x=p.copy()
        for k in range(36):
            idx=np.flatnonzero(g==k);x[idx]=rng.permutation(p[idx])
        jobs.append(dict(part=1,lane=(i+rep-1)%2,job_id=f'B_{seed}_r{rep}',block='P5A',arm='B',loss='CE',seed=seed,rep=rep,vector=sha(x.tobytes())))
df=pd.DataFrame(jobs);df.to_csv(D/'matrix.csv',index=False)
assert df.groupby(['seed','lane']).size().eq(2).all()
assert len(set(df.vector)|set(old.query("arm=='B'").vector))==25
s=(P/'worker.py').read_text(encoding='utf8')
s=cut(s,'"""P4ABC','import hashlib','"""P5A. Training and checkpoint code inherited from P4A."""\n')
s=cut(s,'PART=int','D=Path(','''PART=1
WB=False
from nico_input import prepare_input
DATA='nico'
N=5400
G=36
TAIL=N%128
NB=N//128+1
NC=6
''')
s=s.replace('P4_WORK','P5_WORK').replace('P4_INPUT','P5_INPUT').replace('P4_TEMP','P5_TEMP').replace('p4abc_','p5a_')
s=cut(s,'def dist(row):','def splits():','''from functools import lru_cache
@lru_cache(maxsize=20)
def permuted(seed,rep):
    rng=np.random.default_rng([51501,int(seed),int(rep)])
    x=vec['A'].copy()
    for k in range(36):
        ix=np.flatnonzero(vec['g']==k)
        x[ix]=rng.permutation(vec['A'][ix])
    return x
def dist(row):
    return permuted(row.seed,row.rep)
''')
s=cut(s,'    assert len(jobs)==','    for k in range(G):','''    assert len(jobs)==jobs.job_id.nunique()==20 and jobs.groupby('lane').size().tolist()==[10,10]
    assert set(zip(jobs.seed,jobs.rep))=={(s,r) for s in plan['seeds'] for r in range(1,5)}
    assert (jobs.loss=='CE').all() and (jobs.block=='P5A').all() and (jobs.arm=='B').all()
    assert len(set(jobs.vector)|{digest(vec['B'+str(s)].tobytes()) for s in plan['seeds']})==25
    own=jobs;p=vec['A']
    from scipy.stats import rankdata
    active=pd.read_csv(D/'active.csv')
    for x in (tr,va,te):
        assert np.array_equal(active.loc[active.split_name==x.split_name.iloc[0],'img_id'],x.img_id)
    assert active.omit_in_unique_sensitivity.sum()==4
''')
s=s.replace("assert row.job_id==f'{row.block}_{row.loss}_{row.arm}_{row.seed}'","assert row.job_id==f'B_{row.seed}_r{row.rep}'")
s=s.replace("        v=dist(row)\n","        v=dist(row)\n        for k in range(36):\n            i=vec['g']==k\n            np.testing.assert_array_equal(np.sort(v[i]),np.sort(p[i]))\n")
s=cut(s,'    for block,loss in (','        r=jobs[',"    for block,loss in [('P5A','CE')]:\n")
s=cut(s,"    if not WB:\n        name='convnext","    smoke(torch.device")
s=s.replace("W/('P4ABC_part'+str(part))","W/'P5A_runs'").replace("W/('P4ABC_part'+str(part)+'_results.zip')","W/'P5A_results.zip'")
s=s.replace('assert len(queue)==(8 if lane==0 else 7)','assert len(queue)==10')
s=s.replace("P4ABC_errors_","P5A_errors_").replace("assert part in (1,2,3,4)","assert part==1")
s=cut(s,"        elif mode=='merge':","        else:raise ValueError(mode)")
s=cut(s,"    name=W/'P5A_results.zip'","    paths=['run_lock",'''    from analyze import analyze
    out=W/'P5A_tables';out.mkdir(exist_ok=True)
    analyze(D,root,out)
    name=W/'P5A_results.zip'
''')
s=s.replace("        for p in paths:z.write(root/p,p)","        for p in paths:z.write(root/p,p)\n        for f in sorted(out.glob('*.csv')):z.write(f,'tables/'+f.name)")
s=s.replace("print('Part complete. Keep checkpoints and download',name,'for joint analysis.',flush=True)","print('Done. Download',name,flush=True)")
s=s.replace("if e==1:",'if e==resumed+1:')
s=s.replace("        fit(r,torch.device('cuda:0'),train,val,va)","        fit(r,torch.device('cuda:0'),train,val,va)")
(D/'worker.py').write_text(s,encoding='utf8')
compile(s,'worker.py','exec')
files=['protocol.json','baseline.csv','baseline.npz','sources.csv','matrix.csv','nico.csv','active.csv','nico.npz','nico.json','historical.py','nico_input.py','kaggle_inputs.py','worker.py','analyze.py']
put('bundle.json',{fn:sha((D/fn).read_bytes()) for fn in sorted(files)})
print('Verified all 15 P4A CE baselines and 20 distinct new shuffles.')
if (D/'notebook.py').exists():exec(compile((D/'notebook.py').read_text(encoding='utf8'),'notebook.py','exec'))
