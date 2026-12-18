"""Build paper figures and matched diagnostics from verified offline measurements."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
D=Path(__file__).resolve().parent
root=D.parent
a=pd.read_csv(D/'source_exposure.csv')
v=pd.read_csv(D/'sampling_probabilities.csv.gz')
m=pd.read_parquet(root/'data/roadvehicles/data/final_dataset/composite_manifest.parquet')
v=v.merge(m[['img_id','foreground_source_image_id','foreground_instance_id','background_source_id']],on='img_id',validate='many_to_one')
totals=[]
for (reg,policy),g in v.groupby(['regime','policy']):
 row={'regime':reg,'policy':policy}
 for col in ['img_id','foreground_instance_id','foreground_source_image_id','background_source_id']:
  mass=g.groupby(col).p.sum()
  row[col]=-np.expm1(len(g)*np.log1p(-mass)).sum()
 totals.append(row)
pd.DataFrame(totals).to_csv(D/'unique_sources_per_epoch.csv',index=False)
gr=pd.read_csv(D/'accuracy_by_group_seed.csv')
ab=['Hwy','Lot','City','Bridge','Constr','Desert','Park','Forest']
def scores(reg):
 return gr.query('regime==@reg').groupby(['group','method']).acc.mean().unstack()
def policy(reg,name):
 return a[(a.regime==reg)&(a.policy==name)].set_index('group').sort_index()
def heat(ax,data,title,fmt,cmap,vmin,vmax):
 x=data.to_numpy().reshape(4,8);im=ax.imshow(x,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto')
 ax.set_title(title,fontsize=11);ax.set_xticks(range(8),ab,fontsize=8);ax.set_yticks(range(4),['Car','Moto','Truck','Bike'],fontsize=9)
 for y in range(4):
  for b in range(8):
   color=im.cmap(im.norm(x[y,b])); lum=sum(c*t for c,t in zip(color,[.299,.587,.114]))
   ax.text(b,y,format(x[y,b],fmt),ha='center',va='center',fontsize=8,color='black' if lum>.53 else 'white')
fig,axs=plt.subplots(2,2,figsize=(10,5.0),layout='constrained')
h=policy('Hard','Default');pc=policy('Hard','PerClass');s=scores('Hard')
heat(axs[0,0],h.n,'Available training images','.0f','Blues',0,530)
heat(axs[0,1],h.ratio,'Default sampling mass / uniform mass','.2f','YlGnBu',0,4)
heat(axs[1,0],100*(pc.unique-h.unique)/h.n,'Change in expected unique coverage (pp)','.0f','YlGnBu',0,65)
heat(axs[1,1],s.PerClassCE-s.Default,'Change in group test accuracy (pp)','.0f','RdBu',-21,21)
fig.savefig(root/'paper_roadvehicles/figures/group_audit.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained')
x=100*(pc.unique-h.unique)/h.n;y=s.PerClassCE-s.Default
for j,name in enumerate(['Car','Motorcycle','Truck','Bicycle']):
 ix=np.arange(8*j,8*j+8);axs[0].scatter(x[ix],y[ix],s=28,label=name)
axs[0].axhline(0,lw=.7,color='gray');axs[0].legend(fontsize=7);axs[0].set(xlabel='Change in expected unique coverage (pp)',ylabel='Change in group accuracy (pp)',title='RoadVehicles Hard, 32 groups')
s2=scores('NICO');d=s2.PerClassCE-s2.Default
for i,name in enumerate(['Mammals','Birds','Plants','Airways','Waterways','Landways']):
 ix=np.arange(i*6,i*6+6);axs[1].scatter(i+np.linspace(-.16,.16,6),d[ix],color='#397889',s=22);axs[1].plot([i-.22,i+.22],[d[ix].mean()]*2,color='#a04130',lw=2.4)
axs[1].set_xticks(range(6),['Mamm.','Birds','Plants','Air','Water','Land'],fontsize=8);axs[1].axhline(0,lw=.7,color='gray');axs[1].set(ylabel='Change in group accuracy (pp)',title='NICO++95, 36 groups')
fig.savefig(root/'paper_sampling_diagnostics/figures/paired_groups.pdf');plt.close(fig)
pd.concat([x.rename('delta_coverage_pp'),y.rename('delta_accuracy_pp')],axis=1).to_csv(D/'paired_hard.csv')
print('Hard rank correlation',x.corr(y,method='spearman'),'coverage range',x.min(),x.max(),'median',x.median(),'largest accuracy rise/fall:',y.idxmax(),y.idxmin())
