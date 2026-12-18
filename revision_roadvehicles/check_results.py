"""Recompute benchmark outcomes and paired group diagnostics from archived predictions."""
from pathlib import Path
import hashlib, json, platform, subprocess
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
RES=ROOT/'results'
DATA=ROOT/'data/roadvehicles/data/final_dataset'
rv=pd.read_parquet(DATA/'composite_manifest.parquet')
assert len(rv)==12000 and (rv.group_id==8*rv.y+rv.place).all()
for key in ['img_id','candidate_id','output_sha256','foreground_source_image_id','foreground_instance_id','background_source_id']:
    assert rv.groupby(key).split.nunique().max()==1,key
methods={'Hard':{},'Moderate':{},'NICO':{},'1x':{},'2x':{},'4x':{}}
for reg,path,names in [
 ('Hard','matrix_c_hard/exact_matrix_c_300ep',{'ERM':'erm','Default':'poter_f0p1','GroupDRO':'groupdro','FixedCE':'poter_f0p3'}),
 ('Hard','auto_ess_l1/matrix_c_hard',{'PerClassCE':'poter_auto_ess_t0p43'}),
 ('Hard','dual_chi2/matrix_c_hard',{'Dual':'dual_chi2_t0p43_r0p50'}),
 ('Moderate','dual_chi2/matrix_c_moderate',{'ERM':'erm','Default':'poter_f0p10','GroupDRO':'groupdro','Dual':'dual_chi2_t0p43_r0p50'}),
 ('NICO','dual_chi2/external_nicopp95',{'Default':'poter_a0p10','PerClassCE':'auto_ess_prospective','Dual':'dual_chi2_prospective','ERM':'erm','GroupDRO':'groupdro_oracle','Global':'A6_global_ess_dro'}),
 ('NICO','dual_chi2/external_nicopp95_gateb1',{'Matched':'B1_4_global_matched_dro','CB':'B1_2_clsbal_dro'})]:
 for name,stem in names.items(): methods[reg][name]=[RES/path/(stem+'_s'+str(s)) for s in [1,2,3]]
for reg in ['1x','2x','4x']:
 for d in sorted((RES/'dual_chi2/r1_imbalance'/reg).glob('*_s1')):
    methods[reg][d.name[:-3]]=[d.parent/(d.name[:-1]+str(s)) for s in [1,2,3]]
rows=[];group_rows=[]; inputs={}; paired={}
for reg,meth in methods.items():
 ids=None
 for method,dirs in meth.items():
  for seed,d in enumerate(dirs,1):
   path=d/'test_predictions.csv';p=pd.read_csv(path).sort_values('img_id').set_index('img_id')
   assert p.index.is_unique
   lab=p[['y_true','group_id']]
   if ids is None:ids=lab
   else:pd.testing.assert_frame_equal(ids,lab)
   p['hit']=p.y_true==p.y_pred
   assert (p.hit==p.correct).all()
   g=p.groupby('group_id').hit.agg(['size','mean'])
   assert len(g)==(36 if reg=='NICO' else 32) and g['size'].nunique()==1
   avg=p.hit.mean()*100;wga=g['mean'].min()*100
   ev=json.loads((d/'test_eval.json').read_bytes())
   assert abs(ev['test_wga_percent']-wga)<.001 and abs(ev['test_avg_percent']-avg)<.001
   rows.append([reg,method,seed,avg,wga,g['mean'].nsmallest(4).mean()*100,','.join(map(str,g.index[g['mean']==g['mean'].min()]))])
   for i,r in g.iterrows():group_rows.append([reg,method,seed,i,int(r['size']),r['mean']*100])
   inputs[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
   if reg=='Hard' and method in ['Default','PerClassCE']:paired[method,seed]=p
metrics=pd.DataFrame(rows,columns=['regime','method','seed','avg','wga','worst4_mean','worst_group_ids'])
metrics.to_csv(OUT/'metrics_by_seed.csv',index=False)
groups=pd.DataFrame(group_rows,columns=['regime','method','seed','group','test_n','acc'])
groups.to_csv(OUT/'accuracy_by_group_seed.csv',index=False)
# Paired test uncertainty conditional on the three trained seed pairs.
base=paired['Default',1];src=rv.set_index('img_id').loc[base.index]; gi=base.group_id.to_numpy()
rng=np.random.default_rng(7429); boots={}
for key in ['img_id','foreground_source_image_id','background_source_id']:
 codes=pd.factorize(src[key] if key!='img_id' else src.index)[0]
 estimates=[]
 for rep in range(2000):
    w=rng.poisson(1,codes.max()+1)[codes]
    den=np.bincount(gi,weights=w); assert min(den)>0
    score=lambda m,s:np.min(np.bincount(gi,weights=w*paired[m,s].hit.to_numpy())/den)
    estimates.append(100*np.mean([score('PerClassCE',s)-score('Default',s) for s in [1,2,3]]))
 boots[key]=np.percentile(estimates,[2.5,97.5]).tolist()
# Conditional probability of a class given categorical background and allocation feasibility.
cap=rv[rv.split=='train'].groupby(['y','place']).size().unstack().to_numpy()
pairs=[(1,2),(3,5),(4,0),(6,7)]
matrices={}
for tag in ['single','dual']:
 a=np.zeros_like(cap)
 for j,(b1,b2) in enumerate(pairs):
    a[j,b1],a[j,b2]=(214,70) if tag=='single' else (142,142)
    for k in [1,2,3]:
        # Residual allocations use the same ordered offsets in each row/column.
        a[(j+k)%4,b1]=12 if tag=='single' else [12,36,60][k-1]
        a[(j+k)%4,b2]=60 if tag=='single' else [60,36,12][k-1]
 assert (a<=cap).all() and (a.sum(0)==250).all() and (a.sum(1)==500).all() and a.min()==12
 matrices[tag]={'counts':a.tolist(),'min':int(a.min()),'bayes':float(a.max(0).sum()/2000),'mi_bits':float(np.sum(a/2000*np.log2(a/62.5))),'min_slack':int((cap-a).min())}
for p in [DATA/'metadata.csv',DATA/'reference_manifest.csv',DATA/'composite_manifest.parquet',ROOT/'audit_verification/group_weight_diagnostics.csv']:
 inputs[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
(OUT/'evidence.json').write_text(json.dumps({'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'python':platform.python_version(),'n_runs':len(rows),'paired_bootstrap':boots,'proposed_matrices':matrices,'input_sha256':inputs},indent=2))
print('runs',len(rows),'bootstrap',boots,'matrices',matrices)
for reg in ['Hard','NICO']:
 a=groups[groups.regime==reg].groupby(['group','method']).acc.mean().unstack()
 delta=a.PerClassCE-a.Default
 print(reg,'CE accuracy delta',sum(delta>1e-8),sum(delta< -1e-8),delta.min(),delta.max(),'quartiles',delta.quantile([.25,.5,.75]).values)
 print('class mean delta',delta.groupby(delta.index//(8 if reg=='Hard' else 6)).mean().round(2).tolist())
print(metrics[metrics.regime.isin(['Hard','Moderate'])].groupby(['regime','method'])[['avg','wga','worst4_mean']].mean().round(2))
