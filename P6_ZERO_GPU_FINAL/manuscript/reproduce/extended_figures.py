"""Rebuild the two additional figures and paired summaries using the supplied small data files."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import t
here=Path(__file__).resolve().parent
out=here.parent/"figures"
out.mkdir(exist_ok=True)
blue,red,dark,gray='#176497','#AE471C','#1F3041','#DCE2E7'
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','text.color':dark,'axes.labelcolor':dark,'xtick.color':dark,'ytick.color':dark,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a4b2bc','pdf.fonttype':42,'axes.titleweight':'bold','axes.titlesize':8.8})
v=pd.read_csv(here/'airways_dim.csv')
fig,axes=plt.subplots(1,3,sharey=True,figsize=(5.12,1.39))
fig.subplots_adjust(left=.06,right=.99,top=.80,bottom=.25,wspace=.15)
for i,(ax,arm,title,color) in enumerate(zip(axes,'ABF',['A   Original','B   Shuffled','F   Reversed'],[blue,dark,red])):
    y=5400*v[arm].values
    np.testing.assert_allclose(np.sort(y),5400*v.A)
    print(title, 'draws',y.sum(),'distinct',(1-(1-y/5400)**5400).sum(),'last inclusion',1-(1-y[-1]/5400)**5400)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=gray,lw=.6)
    ax.bar(range(1,9),y,color=color,width=.72)
    ax.set(xticks=range(1,9),yticks=[0,4,8],xlim=(.35,8.65),ylim=(0,9.1))
    ax.tick_params(length=0,labelsize=7.2,pad=2)
    ax.set_title(title,color=color,pad=3)
fig.text(.53,-.035,'Training record in ascending order of original probability',ha='center')
fig.savefig(out/'exposure.pdf',bbox_inches='tight',pad_inches=.025)
plt.close(fig)
print('uniform expected coverage',8*(1-(1-v.A.mean())**5400))
def ci(z):
    mu=z.mean()
    h=t.ppf(.975,4)*z.std(ddof=1)/np.sqrt(5)
    return (mu,mu-h,mu+h)
data=pd.read_csv(here/'initial_wga.csv')
fig,axes=plt.subplots(1,2,figsize=(5.1,1.83))
fig.subplots_adjust(left=.08,right=.98,bottom=.25,top=.82,wspace=.22)
for ax,name,title in zip(axes,['Spawrious','NICO_B2'],['Spawrious','NICO++ B2']):
    cols=['F','Neg','B','Pos','A']
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=gray,lw=.55)
    ax.set(xticks=range(5),xticklabels=cols,xlim=(-.2,4.2))
    if name=='Spawrious':ax.set(ylim=(44,83),yticks=[50,60,70,80])
    else:ax.set(ylim=(24,68),yticks=[30,40,50,60])
    ax.set_title(title,pad=5)
    ax.tick_params(length=0,pad=3)
    for loss,style,c,label in [('CE','o-',blue,'CE'),('FastDRO','s--',red,'Fast-DRO')]:
        X=data.query('dataset==@name and loss==@loss')[cols]
        assert len(X)==5 and (X.Pos>X.Neg).all()
        print(name,loss,'Pos-Neg',ci(X.Pos-X.Neg),'A-Pos',ci(X.A-X.Pos))
        ax.plot(range(5),X.values.T,color=c,alpha=.18,lw=.55)
        ax.plot(range(5),X.mean().values,style,color=c,ms=3.8,lw=1.55,label=label)
axes[0].set_ylabel('Test WGA (%)',labelpad=2)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.53,-.11),frameon=False,ncol=2,handlelength=2.5)
fig.savefig(out/'intermediate.pdf',bbox_inches='tight',pad_inches=.025)
plt.close(fig)
for name,x in pd.read_csv(here/'knn_wga.csv').groupby('loss'):
    print(name,'5NN D',ci(2*x.B_shared-x.A_alt-x.F_alt))
