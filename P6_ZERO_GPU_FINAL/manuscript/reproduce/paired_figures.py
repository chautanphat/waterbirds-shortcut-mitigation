"""Generate manuscript figures from released CSV tables. Run from any directory."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
root=Path(__file__).resolve().parent
out=root.parent/'figures'
out.mkdir(exist_ok=True)
C=pd.read_csv(root/'P4ABC_joint/contrasts.csv').query("test=='primary' and stage=='selected' and metric=='wga' and loss=='CE'")
W=pd.read_csv(root/'Waterbirds_paired.csv',dtype={'ESS_ratio':str}).query("stage=='selected'")
M=pd.read_csv(root/'NICO_named_group_means.csv').query("test=='primary' and stage=='selected' and model=='P4A_CE'")
H=pd.read_csv(root/'Waterbirds_groups.csv').query("stage=='selected' and ESS_ratio==0.43")
blue='#176497'
rust='#AE471C'
teal='#00776D'
ink='#1F3041'
pale='#DFE5EB'
plt.rcParams.update({'font.size':8.0,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a4b2bc','pdf.fonttype':42,'axes.titleweight':'bold','axes.titlesize':8.6,'xtick.labelsize':7.6,'ytick.labelsize':7.6})
def fmt(a):
    a.tick_params(axis='y',length=0,pad=5)
    a.tick_params(axis='x',length=2)
    a.grid(axis='x',lw=.5,color=pale)
    a.set_axisbelow(True)
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(5.15,1.70),sharey=True)
fig.subplots_adjust(left=.31,right=.99,wspace=.13,bottom=.23,top=.84)
for ax,k,title,col,m in zip(axes,['R','G'],['Reversal cost  B − F','Ranking gain  A − B'],[rust,blue],['o','D']):
    fmt(ax)
    ax.axvline(0,color=ink,lw=.8,zorder=1)
    for y,b in enumerate(['P4A','P4B','0.43','0.70']):
        if b.startswith('P'):
            row=C.query('block==@b and contrast==@k').iloc[0]
            val,lo,hi=row['mean'],row.lo95,row.hi95
        else:
            row=W.query('ESS_ratio==@b and effect==@k').iloc[0]
            val,lo,hi=row['mean'],row.seed_lo,row.seed_hi
        ax.errorbar(val,3-y,xerr=[[val-lo],[hi-val]],fmt=m,color=col,ms=4,capsize=2,lw=1.35)
    ax.set(xlim=(-10,20),ylim=(-.47,3.47),xticks=[-10,0,10,20])
    ax.set_title(title,pad=6)
axes[0].set_yticks([3,2,1,0],['NICO++  ResNet (.43)','NICO++  ConvNeXt (.43)','Waterbirds  ResNet (.43)','Waterbirds  ResNet (.70)'])
fig.text(.65,-.06,'Difference in worst-group accuracy (points)',ha='center')
save(fig,'contrasts')
fig,axes=plt.subplots(1,2,figsize=(5.12,2.03))
fig.subplots_adjust(left=.245,right=.98,wspace=.80,top=.82,bottom=.22)
for j,(ax,t) in enumerate(zip(axes,['NICO++ B2','Waterbirds'])):
    fmt(ax)
    if j==0:
        names=['airways/autumn','airways/water','landways/water']
        vals=M.pivot(index='group_name',columns='arm',values='accuracy').loc[names,['B','A']].values
        ax.set(xlim=(45,67),xticks=[45,55,65])
    else:
        names=['landbird/water','waterbird/land']
        vals=H.set_index('group').loc[[1,2],['B','A']].values
        ax.set(xlim=(58,81),xticks=[60,70,80])
    yy=[2,1,0] if j==0 else [1.65,.35]
    ax.set_yticks(yy,names)
    ax.set_ylim(-.45,2.45)
    ax.set_title(t)
    for y,(b,a) in zip(yy,vals):
        ax.plot([a,b],[y,y],lw=1.3,c='#9aa9b3')
        ax.plot(b,y,'o',color='white',mec=ink,mew=1.1,ms=5)
        ax.plot(a,y,'D',color=blue,ms=4.4)
    ax.set_xlabel('Accuracy (%)',labelpad=1)
from matplotlib.lines import Line2D
fig.legend([Line2D([],[],marker='o',color='white',mec=ink,mew=1.1,ms=5),Line2D([],[],marker='D',color=blue,ls='none',ms=4.4)],['B   Shuffled','A   Original'],loc='lower center',bbox_to_anchor=(.55,-.255),frameon=False,ncol=2,handlelength=1)
save(fig,'groups')
fig,axes=plt.subplots(1,2,figsize=(5.1,2.05))
fig.subplots_adjust(left=.10,right=.96,wspace=.42,top=.84,bottom=.2)
for j,(ax,t,keys) in enumerate(zip(axes,['Worst-group accuracy (%)','Paired differences (points)'],['ABF','RG'])):
    ax.set_title(t)
    ax.set(xlim=(-.16,1.42),xticks=[0,1],xticklabels=['0.43','0.70'])
    ax.set_xlabel('ESS fraction',labelpad=1)
    ax.grid(axis='y',lw=.45,color=pale)
    ax.tick_params(length=0)
    for k,col,mark in zip(keys,[blue,ink,rust] if j==0 else [rust,blue],['D','o','s'] if j==0 else ['o','D']):
        v=W.query("effect==@k and ESS_ratio in ['0.43','0.70']").sort_values('ESS_ratio').iloc[:,-5:].values
        ax.plot([0,1],v,color=col,lw=.58,alpha=.34)
        ax.plot([0,1],v.mean(1),marker=mark,color=col,lw=1.65,ms=4.4)
        ax.text(1.09,v.mean(1)[1],k,color=col,weight='bold',va='center')
    if j==0:ax.set(yticks=[50,55,60,65,70,75],ylim=(47,76))
    else:ax.set(yticks=[0,4,8,12,16],ylim=(0,16))
save(fig,'shrinkage')
