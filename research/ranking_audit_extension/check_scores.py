"""Optional local CPU reconstruction on available Spawrious images. No training."""
from pathlib import Path
import sys,os,io,hashlib,ast,subprocess,json
from zipfile import ZipFile
import numpy as np,pandas as pd
from PIL import Image
import torch
from scipy.stats import spearmanr
D=Path(__file__).resolve().parent
R=D.parents[1]
out=Path(os.environ.get('P0_OUTPUT',str(D/'p0_evidence')))
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(R/'revision_ot_diagnostics'))
import run_spawrious_cpu as cpu
torch.set_num_threads(8)
if not __debug__:raise RuntimeError('Run without -O')
def sha(x):return hashlib.sha256(x).hexdigest()
revision='a4a46ffe3d08c7453b67bb19c394baa7b7a58e0a'
def solver_tree(s):
    fn=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='compute_ot_potentials')
    # Ignore docstring and moved torch import only.
    fn.body=[x for x in fn.body[1:] if not(isinstance(x,ast.Import) and ast.unparse(x)=='import torch')]
    return ast.dump(fn)
code=subprocess.check_output(['git','show',revision+':ot_reweight.py'],cwd=R)
with ZipFile(R/'revision_ot_diagnostics/incoming_zips/NICO_B2_R6_Reverse_CE_v1_curve_results.zip') as z:
    b2=z.read('bundle/ot_reweight.py')
    mf=pd.read_csv(io.BytesIO(z.read('bundle/b2_manifest.csv')))
local=(R/'baselines/poter/ot_reweight.py').read_bytes()
assert solver_tree(code)==solver_tree(b2)==solver_tree(local)
record=dict(reference_commit=revision,upstream_sha256=sha(code),local_sha256=sha(local),
    nico_sha256=sha(b2),solver_core_equal=True,torch=torch.__version__,threads=torch.get_num_threads())
data=R.parent/'track_1.zip'
if data.is_file():
    with ZipFile(data) as z:
        paths={s.split('/')[-3]+'/'+s.split('/')[-2]+'/'+s.split('/')[-1] for s in z.namelist() if s.count('/')>=2}
        record['nico_matching_paths']=sum(p in paths for p in mf.img_path)
frame=pd.read_csv(cpu.EVIDENCE/'manifest.csv')
for r in frame.itertuples():
    a=(cpu.IMAGES/r.image_path).read_bytes()
    assert sha(a)==r.sha256
    with Image.open(io.BytesIO(a)) as im:assert sha(im.convert('RGB').tobytes())==r.rgb_sha256
record['verified_images']=len(frame)
cp=Path(torch.hub.get_dir())/'checkpoints/resnet50-0676ba61.pth'
record['weights_sha256']=sha(cp.read_bytes())
assert record['weights_sha256']==json.loads((D/'P1_protocol.json').read_text())['train']['pretrained_sha256']
eligible=frame[frame.split.isin(['train','ot_reference'])].reset_index(drop=True)
features=cpu.extract_features(eligible,cp)
mask=eligible.split.eq('train').to_numpy()
x,y=features[mask],eligible.y[mask].values
v,vy=features[~mask],eligible.y[~mask].values
f=cpu.compute_ot_potentials(x,y,v,vy,device='cpu')
orig=pd.read_csv(cpu.EVIDENCE/'sampling_probabilities.csv',float_precision='round_trip')
np.testing.assert_array_equal(orig.archive_member,eligible[mask].archive_member)
record.update(max_score_error=float(abs(f-orig.ot_score).max()),rho=float(spearmanr(f,orig.ot_score).statistic),
              feature_hash=sha(features.tobytes()))
from scipy.special import logsumexp
rows=[]
exact=np.empty_like(f)
diag=[]
for c in np.unique(y):
    xt=torch.as_tensor(x[y==c],dtype=torch.float32)
    xv=torch.as_tensor(v[vy==c],dtype=torch.float32)
    C=torch.cdist(xt,xv,p=2).pow(2)
    reg=float(C.mean().item()*.03)
    K=torch.exp(-C/reg)
    n,m=K.shape
    a=torch.full((n,),1./n);b=torch.full((m,),1./m)
    u=torch.ones(n);vv=torch.ones(m)
    hit=False
    for it in range(300):
        prev=u
        u=a/(K.mv(vv)+1e-12)
        vv=b/(K.t().mv(u)+1e-12)
        change=(u-prev).abs().max().item()
        if it%20==0 and change<1e-6:
            hit=True
            break
    plan=u[:,None]*K*vv[None,:]
    trace=(reg*torch.log(torch.clamp(u,min=torch.finfo(torch.float32).tiny))).numpy().astype(float)
    med=np.median(trace)
    standardized=(trace-med)/np.median(abs(trace-med))
    np.testing.assert_allclose(standardized,f[y==c]-np.median(f[y==c]),atol=1e-10)
    # Exploratory numerical comparison only. Use identical float32 costs and
    # regularization, then carry out the updates in log space in float64.
    lk=-C.numpy().astype(float)/reg
    lv=np.zeros(m)
    for step in range(1,10001):
        lu=-np.log(n)-logsumexp(lk+lv[None,:],axis=1)
        lv=-np.log(m)-logsumexp(lk+lu[:,None],axis=0)
        if step%10==0:
            mat=np.exp(lk+lu[:,None]+lv[None,:])
            er=max(abs(mat.sum(1)-1/n).sum(),abs(mat.sum(0)-1/m).sum())
            if er<1e-10:break
    assert er<1e-10
    raw=reg*lu
    exact[y==c]=(raw-np.median(raw))/np.median(abs(raw-np.median(raw)))
    diag.append(dict(y=int(c),log_steps=step,log_residual=er))
    rows.append(dict(y=int(c),n=n,m=m,updates=it+1,stop=hit,max_delta_u_last=change,
          plan_mass=float(plan.sum()),row_L1=float((plan.sum(1)-a).abs().sum()),column_L1=float((plan.sum(0)-b).abs().sum())))
exact-=exact.min()
pw,_=cpu.compute_global_auto_ess_weights(exact,y,0.43/(np.sum(.25**2/np.bincount(y))*len(y)),20.)
pw/=pw.sum()
pp=orig.matched.to_numpy()
groups=[]
for i in range(16):
    sel=(orig.group.to_numpy()==i)
    groups.append(dict(group=i,n=int(sel.sum()),rho=spearmanr(pp[sel],pw[sel]).statistic,
                       mass_original=pp[sel].sum(),mass_log=pw[sel].sum(),
                       tv_contribution=abs(pp[sel]-pw[sel]).sum()/2))
record.update(sensitivity_tv=abs(pw-pp).sum()/2,log_ess=1/(pw@pw),
              mean_group_rho=float(np.mean([r['rho'] for r in groups])))
pd.DataFrame(groups).to_csv(out/'spaw_group_sensitivity.csv',index=False)
pd.DataFrame(rows).merge(pd.DataFrame(diag),on='y').to_csv(out/'spaw_sinkhorn_replay.csv',index=False)
(out/'score_replay.json').write_text(json.dumps(record,indent=2))
print(record,rows)

