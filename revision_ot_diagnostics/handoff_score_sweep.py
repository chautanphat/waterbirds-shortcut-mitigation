"""Frozen-score sensitivity on the locally available canonical B2 cache (CPU only)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'baselines/poter'))
from ot_reweight import compute_global_auto_ess_weights
HERE=ROOT/'revision_ot_diagnostics'
folder=HERE/'extracted/nico_b2_e1'
z=np.load(folder/'b2_ot_scores.npz'); f,y,ids=z['f_star'],z['y_train'],z['img_ids']
manifest=pd.read_csv(folder/'b2_manifest.csv').set_index('img_id').loc[ids]
conf=manifest.role.eq('C').to_numpy(); n=np.bincount(y); ceiling=len(n)**2/(1/n).sum(); rows=[]
for tau in np.arange(.10,.701,.05):
    for name,denom in [('Nominal',len(y)),('Matched',ceiling)]:
        target=tau*denom/len(y)
        if target>ceiling/len(y)+1e-10:
            rows.append(dict(policy=name,tau=tau,status='algebraically infeasible')); continue
        w,info=compute_global_auto_ess_weights(f,y,target_ess_ratio=target)
        p=w/w.sum(); ey=[]
        for k in range(len(n)):
            r=p[y==k]/p[y==k].sum(); ey.append(1/(r@r)/n[k])
        rows.append(dict(policy=name,tau=tau,status='reached' if info['target_reached'] else 'fallback',relative=1/(p@p)/ceiling,emin=min(ey),emax=max(ey),conflict=p[conf].sum(),enrichment=p[conf].sum()/conf.mean()))
df=pd.DataFrame(rows); df.to_csv(HERE/'evidence/handoff_b2_score_sweep.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(9,2.7),layout='constrained')
for name in ['Nominal','Matched']:
    d=df[(df.policy==name)&df.status.eq('reached')]
    axs[0].plot(d.tau,d.relative,'o-',label=name)
    axs[1].plot(d.tau,d.emin,label=name); axs[1].fill_between(d.tau,d.emin,d.emax,alpha=.2)
    axs[2].plot(d.tau,d.enrichment,'o-',label=name)
axs[0].axvspan(ceiling/len(y),.7,color='red',alpha=.08)
for ax,title in zip(axs,['ESS / attainable ceiling','Within-class ESS range','Conflict mass / inventory share']):
    ax.set(title=title,xlabel='Requested target',xlim=(.1,.7)); ax.tick_params(labelsize=8)
axs[0].legend(fontsize=8); fig.savefig(ROOT/'paper_ot_diagnostics/figures/b2_score_sweep.pdf'); plt.close(fig)
print(df.to_string(index=False))
