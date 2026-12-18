"""P6 figures and reported tables, run after p6.py."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
base=Path(__file__).resolve().parents[1];r=base/'results';dest=base/'figures'
def data(s):return pd.read_csv(r/('p6_'+s+'.csv'))
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':'#b3c3cf','font.family':'DejaVu Sans','text.color':'#1c3045','xtick.color':'#1c3045','ytick.color':'#1c3045','axes.titleweight':'bold','axes.titlesize':9})
dark='#172f4b';orange='#b33f19';teal='#007771'
cl=data('class_level_effects');gr=data('context_level_effects');cf=data('confusion_shift')
for num,filename in enumerate(['fig_class_level_ranking_gain','fig_airways_context_analysis','class_context']):
    panels=[num] if num!=2 else [0,1]
    fig,axes=plt.subplots(1,len(panels),figsize=(5.25,2.2),squeeze=False)
    fig.subplots_adjust(left=.145,right=.97,wspace=.54,bottom=.24,top=.83)
    for ax,i in zip(axes.flat,panels):
        q=cl if i==0 else gr[gr.label=='Airways']
        q=q.query("stage=='selected' and scheme=='fresh4'")
        names=q.label if not i else q.context
        ax.set(yticks=np.arange(5,-1,-1),yticklabels=names,ylim=(-.6,5.6),xlim=(-40,14),xticks=[-30,-20,-10,0,10])
        ax.set_title(['A   Classes','B   Airways contexts'][i],loc='left')
        ax.grid(axis='x',color='#d7e0eb',lw=.55);ax.set_axisbelow(True)
        ax.axvline(0,color=dark,lw=.85)
        ax.tick_params(length=0,pad=3)
        for k,(_,z) in enumerate(q.iterrows()):
            color=orange if z['mean']<0 else teal
            ax.errorbar(z['mean'],5-k,xerr=z.hi-z['mean'],fmt='o',ms=4,mfc=color,color=color,lw=1.4,capsize=2.2)
    fig.text(.55,.012,'Original minus mean of four new shuffles (points)',ha='center')
    fig.savefig(dest/(filename+'.pdf'));plt.close(fig)
fig,ax=plt.subplots(figsize=(5.2,2.08));fig.subplots_adjust(left=.112,right=.99,bottom=.24,top=.84)
q=pd.read_csv(base/'inputs/groups.csv').query("stage=='selected' and sample=='primary'").groupby(['seed','arm']).accuracy.min().unstack()
for j,(seed,z) in enumerate(q.iterrows()):
    y=4-j;mid=(z.A+z.F)/2
    ax.hlines(y,z.F,z.A,color='#b5c2ce',lw=1.1)
    ax.plot(z.A,y,'D',color=dark,ms=4.8)
    ax.plot(z.F,y,'s',color=orange,ms=4.8)
    ax.plot(mid,y,'|',color='#52667c',ms=9,mew=1.4)
    ax.plot(z.B,y,'o',mec=teal,mew=1.15,mfc='white',ms=5.2)
    for k,dy in enumerate([.33,.16,-.16,-.33]):
        ax.plot(z['r'+str(k+1)],y+dy,'o',color=teal,ms=3.3)
ax.set(yticks=range(5),yticklabels=range(41005,41000,-1),xticks=np.arange(34,55,4),xlim=(32.7,55.4),ylim=(-.51,4.51),xlabel='Selected worst-group accuracy (%)')
ax.set_axisbelow(True);ax.grid(axis='x',lw=.55,color='#dae2ec');ax.tick_params(length=0,pad=3)
handles=[Line2D([],[],ls='',marker=m,color=c,ms=7 if i==2 else 4.5,mfc='white' if i==3 else c,mew=1.1) for i,(m,c) in enumerate(zip('Ds|oo',[dark,orange,'#52667c',teal,teal]))]
ax.legend(handles,['Original','Reverse','Midpoint','Earlier B','New B'],ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,.99),handletextpad=.15,columnspacing=.9,handlelength=1.)
fig.savefig(dest/'matched.pdf')
def fmt(x):return '$%.2f$'%(0 if abs(x)<.005 else x)
def ci(x):return r'\ci{%.2f}{%.2f}{%.2f}'%(x['mean'],x.lo,x.hi)
def row(q):return ' & '.join(q)+r'\\'
def table(name,lines):(r/(name+'.tex')).write_text('\n'.join(lines)+'\n')
ms=data('shuffle_effects').query("stage=='selected'").set_index(['scheme','effect'])
table('comparison',[row([name]+[ci(ms.loc[k,e]) for e in 'RGD']) for k,name in [('historical','Original'),('all5','All five'),('fresh4','Four new')]])
table('classresults',[row([q.label]+[fmt(q[k]) for k in 'ABF']+[ci(q),str(q.pos)+'/5']) for _,q in cl.query("stage=='selected' and scheme=='all5'").iterrows()])
def confmat(arm):
    q=cf.query("stage=='selected' and scheme=='all5' and context=='All'")
    names=cl.label.unique()
    X=q.pivot(index='label',columns='predicted',values=arm)
    return [row([i]+[fmt(X.loc[i,j]) for j in names]) for i in names]
table('cmats',sum(([r'\multicolumn{7}{l}{\textit{'+label+r'}}\\']+confmat(k)+[r'\midrule'] for k,label in [('A','Original'),('B','Five shuffles'),('F','Reverse'),('mean','Original minus shuffled')]),[])[:-1])
texrows=[]
for _,k in gr.query("stage=='selected' and scheme=='all5'").iterrows():
    if k.group and k.group%6==0:texrows.append(r'\midrule')
    line=gr[gr.group==k.group].set_index(['stage','scheme'])['mean']
    texrows.append(row([k.label+'/'+k.context,str(k.n)]+[fmt(k[i]) for i in 'ABF']+[fmt(line.loc[h,s]) for h,s in [('selected','historical'),('selected','all5'),('selected','fresh4'),('e100','all5')]]))
table('groups6',texrows)
s=data('all_settings').query("stage=='selected'").set_index(['setting','effect'])
settings=[('P4A_CE','NICO++ CE'),('P4A_FastDRO',r'NICO++ \dro{}'),('P4B_CE','NICO++ ConvNeXt'),('P2_CE','Waterbirds CE .43'),('P2_FastDRO',r'Waterbirds \dro{} .43'),('P4C_CE','Waterbirds CE .70')]
lines=[];bottom=[]
for k,name in settings:
    if k in ('P4A_CE','P2_CE'):lines+=[r'\multicolumn{7}{@{}l}{\emph{'+('NICO++ B2' if k=='P4A_CE' else 'Waterbirds')+r'}}\\']
    extra=lambda e:r'^\dagger' if k=='P4A_CE' and e in 'RD' else ''
    lines+=[row([('ConvNeXt' if k=='P4B_CE' else 'ResNet')+(' CE' if k.endswith('CE') else r' \dro{}'),'.70' if k=='P4C_CE' else '.43']+['$%.2f%s$'%(s.loc[k,e]['mean'],extra(e)) for e in 'ABFRG'])]
    if k=='P4B_CE':lines+=[r'\midrule']
    bottom+=[row([name]+['$[%.2f,%.2f]$'%(s.loc[k,e].lo,s.loc[k,e].hi) for e in 'RG']+[ci(s.loc[k,'D']).replace('}{',extra('D')+'}{',1)])]
table('settings',lines);table('intervals',bottom)
