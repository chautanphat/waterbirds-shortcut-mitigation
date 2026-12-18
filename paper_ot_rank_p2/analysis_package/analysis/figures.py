"""Draw all four vector figures from the audit files."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd
root=Path(__file__).resolve().parent
dest=root.parent/'figures'
dest.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
   'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
   'axes.edgecolor':'#85959f','axes.linewidth':.6,'xtick.major.size':0,
   'ytick.major.size':0,'text.color':'#152D3F','xtick.color':'#152D3F','ytick.color':'#152D3F'})
navy='#134674'; orange='#B44816'; teal='#007566'; grey='#7E909C'
arms=['F','Neg','B','Pos','A']
names=['Spawrious','NICO_B2']
def save(f,name):
    f.savefig(dest/(name+'.pdf'),bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None})
    plt.close(f)
z=np.load(root/'NICO_B2.npz')
w=z['p'][0][:,z['train_group']==34]*5400
w=w[:,np.argsort(w[4])]
fig,ax=plt.subplots(figsize=(6.25,1.62))
cmap=LinearSegmentedColormap.from_list('prob',['#f4f8fb','#aacfd7','#338294','#123955'])
ax.imshow(np.sqrt(w),cmap=cmap,aspect='auto',vmin=0,vmax=3)
ax.set_xticks(range(13),range(1,14))
ax.set_yticks(range(5),['F','Neg','B','Pos','A'])
ax.set_xlabel('Training image, ordered by original sampling probability')
for i,row in enumerate(w):
    for j,v in enumerate(row):
        ax.text(j,i,f'{v:.2f}',color='white' if v>3 else '#0b263c',ha='center',va='center',size=8.5)
for j in np.arange(.5,13,1):ax.axvline(j,c='white',lw=1)
for j in np.arange(.5,5,1):ax.axhline(j,c='white',lw=1)
ax.spines['bottom'].set_visible(False)
save(fig,'allocation')
r=pd.read_csv(root/'by_seed.csv').query("split=='test' and metric=='WGA'")
fig,axs=plt.subplots(1,2,figsize=(6.1,2.68),sharey=True)
for i,(d,ax) in enumerate(zip(names,axs)):
    ax.set_title(['Spawrious','NICO++ B2'][i],size=10,weight='bold',loc='left')
    ax.grid(axis='y',color='#d9dfe2',lw=.6)
    ax.set_axisbelow(True)
    for loss,color,marker,label in [('CE',navy,'o','CE'),('FastDRO',orange,'s','Fast-DRO')]:
        y=r[(r.dataset==d)&(r.loss==loss)][arms].to_numpy()
        x=np.arange(5)
        ax.plot(x,y.T,color=color,lw=.65,alpha=.22)
        ax.plot(x,y.mean(0),color=color,lw=2,marker=marker,markersize=5,label=label)
    ax.set_xticks(x,arms)
    ax.set_xlim(-.2,4.2)
    ax.set_ylim(30,82)
    ax.set_yticks(range(30,81,10))
axs[0].legend(loc='lower left',frameon=False,fontsize=9)
axs[0].set_ylabel('Test WGA (%)')
fig.subplots_adjust(wspace=.12)
save(fig,'profiles')
c=pd.read_csv(root/'contrasts.csv').query("split=='test' and metric=='WGA' and contrast=='B-F'")
fig,axs=plt.subplots(1,2,figsize=(6.2,2.1),sharex=True)
for i,(d,ax) in enumerate(zip(names,axs)):
    z=c[c.dataset==d].set_index('loss')
    ax.set_title(['Spawrious','NICO++ B2'][i],loc='left',size=10,weight='bold')
    ax.axvline(0,color=grey,ls='--',lw=.8)
    for s in range(5):
        a,b=z.loc[['CE','FastDRO'],'s'+str(s+1)]
        ax.plot([a,b],[s,s],color='#8096a4',lw=1.3)
        ax.scatter([a],[s],color=navy,marker='o',zorder=4,s=30)
        ax.scatter([b],[s],color=orange,marker='s',zorder=4,s=26)
        ax.text(27,s,f'{b-a:+.0f}'.replace('-','−'),ha='right',va='center',size=9,weight='bold',color=teal)
    ax.set_yticks(range(5),[str(41001+s) for s in range(5)] if not i else ['']*5)
    ax.set_ylim(4.6,-.55)
    ax.set_xlim(-6,28)
    ax.set_xticks([-5,0,5,10,15,20])
    ax.grid(axis='x',lw=.45,color='#d9dfe2')
    ax.set_axisbelow(True)
    ax.text(27,-.86,'Δ',ha='right',color=teal,weight='bold')
    ax.set_xlabel('B − F (percentage points)')
fig.subplots_adjust(wspace=.09)
save(fig,'pairs')
g=pd.read_csv(root/'groups.csv').query("dataset=='NICO_B2' and split=='test'")
fig,axs=plt.subplots(1,2,figsize=(6.2,2.45),sharey=True)
for i,(loss,ax) in enumerate(zip(['CE','FastDRO'],axs)):
    ax.set_title(['Cross-entropy','Fast-DRO'][i],size=10,weight='bold',loc='left')
    for y,ctx,col,marker in [('landways','water',navy,'o'),('airways','water',teal,'^'),('airways','autumn',orange,'s')]:
        v=g[(g['class']==y)&(g.context==ctx)&(g.loss==loss)].set_index('arm').loc[arms]
        ax.plot(arms,v.mean_acc,marker=marker,ms=4.6,lw=1.5,label=y+' / '+ctx,color=col)
    ax.grid(axis='y',lw=.6,color='#d9dfe2')
    ax.set_axisbelow(True)
    ax.set_ylim(34,76)
    ax.set_yticks([40,50,60,70])
axs[0].set_ylabel('Mean group accuracy (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.005),frameon=False,ncol=3,fontsize=8.6,handlelength=1.4,columnspacing=1.2)
fig.subplots_adjust(wspace=.14)
save(fig,'switch')
