from pathlib import Path
import zipfile
import pandas as pd
def article(template,stats,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    table=pd.read_csv(stats/'paired.csv')
    st=pd.read_csv(stats/'summary.csv').set_index(['endpoint','metric','term'])
    def get(term='G',metric='wga'):return st.loc[('selected',metric,term)]
    def bounds(rec):return f"[{rec.lo:.2f},{rec.hi:.2f}]"
    main=table.query("endpoint=='selected' and metric=='wga'").sort_values('seed')
    final=table.query("endpoint=='epoch300' and metric=='wga'")
    n=len(main);assert n in (4,5) and list(main.seed)==list(range(81001,81001+n))
    G,R,H,M=get(),get('R'),get('D'),get('G','macro')
    g=[get('G','g'+str(i))['mean'] for i in range(4)]
    s=(Path(template)/'main.tex').read_text(encoding='utf8')
    def par(start,new):
        nonlocal s
        line=next(l for l in s.splitlines() if l.startswith(start))
        s=s.replace(line,new)
    def rep(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new)
    rep('the shuffle mean is 64 and the gain is +8',r'the shuffle mean is $(72+60+4\times60)/6=62$ and the gain is $+10$')
    par('In five exploratory NICO++ CE pairs',r'In five exploratory NICO++ CE pairs, closer records by mean squared distance to the five nearest same-class conflicting references received larger weights ($R=11.63$ $[4.72,18.55]$, $G=1.20$ $[-3.51,5.91]$). Mean within-group Spearman correlation with OT was 0.711. The archived probability lists and all five shuffles differ from Table~2, precluding a matched comparison with its OT gain.')
    rep('We test which images should receive the largest probabilities once each class and context has a fixed list of weights. We randomly permute the final probabilities within each group, hold that assignment fixed and retrain.',r'Given training group labels, we shuffle a fixed list of probabilities within each class and context and retrain. This tests which training records should receive the largest weights.')
    rep('On Waterbirds the gain is 10.65 points',r'On Waterbirds our class-balanced variant gains 10.65 points')
    rep('The original permutation and training streams share a seed identifier. We estimate a joint average over these streams. Extra shuffles test sensitivity to this coupling.',r'The empirical contrasts average over paired streams. A shared seed identifier establishes neither dependence nor independence. Interpreting this average as the independent-permutation target in Sect.~4.2 requires an additional assumption.')
    par('For the main POTER comparisons,',r'In Table~2, seeds 41001--41005 initialize models and seed PCG64 shuffles in group order, shared across recipes and concentrations. We maximize validation WGA, breaking ties by overall accuracy and then earliest epoch. We also evaluate epoch 100. Table~2 reports 45 fits each on NICO++ and Waterbirds and 30 on Spawrious. Paired Spawrious losses use identical draws. NICO++ adds 20 shuffle fits and 15 LAVA fits (Sect.~\ref{sec:lava}).')
    rep(r'\paragraph{Analysis order.}',r'''\paragraph{Random streams.}
Let $u(v)$ be the first 32-bit word from NumPy SeedSequence with input $v$. For 100-epoch runs, set $b=u(s,e,d)$ for seed $s$, zero-based epoch $e$ and $d=20261215$ on Waterbirds or $20261214$ elsewhere. Torch generators use $b+1$ for draws and $b+2$ for loader workers applying augmentations. Extra permutations use separate keys (Sects.~6.1 and 8.3).

\paragraph{Analysis order.}''')
    par('We reimplement the 300-epoch',r'We reimplement the 300-epoch loop with released augmentations. All 599 conflicting references belong to the 1,199 validation records used to select the earliest maximum WGA. The 5,794 test records stay separate. For seeds $s=81001$--$81005$, initialization and the PCG64 shuffle use $s$. At one-based epoch $e$, draws use $u(s,e,1,8)$ and augmentation uses $u(s,e,2,8)+j$ for zero-based draw $j$.')
    rep('Our main variant balances classes and selects a temperature by ESS. A positive $G$ could depend on those choices. We therefore retain',r'After the main study, we fixed an exploratory follow-up with selected $G$ as its primary contrast. We retain')
    rep('The lower block reports all completed seeds in the follow-up.',r'The lower block reports all complete follow-up blocks.')
    fmt=lambda x:' & '.join(f'${x[c]:.2f}$' for c in 'ABFRGD')+r'\\'
    block='\n'.join([str(int(row.seed))+' & '+fmt(row) for _,row in main.iterrows()]+[r'\midrule','Mean, selected & '+fmt(main.mean(numeric_only=True)),'Mean, epoch 300 & '+fmt(final.mean(numeric_only=True))])
    s=s[:s.index('81001 &')]+block+'\n'+s[s.index(r'\bottomrule',s.index('81001 &')):]
    rep('Four completed seeds.', 'Paired results.' if n==5 else 'Interim results.')
    status='All five blocks are complete.' if n==5 else 'Four blocks are complete. Seed 81005 is excluded pending all three fits.'
    par('Four of five seeds',status+rf" At selection, $A$ exceeds $B$ in {int((main.G>0).sum())} of {n} seeds and $B$ exceeds $F$ in {int((main.R>0).sum())}. The {get('AF')['mean']:.2f}-point endpoint gap comprises a gain of {G['mean']:.2f} and a reversal cost of {R['mean']:.2f} points. Gains range from {G.low:.2f} to {G.high:.2f} and average {final.G.mean():.2f} at epoch 300.")
    par('Descriptive 95',rf"Paired 95\% $t$ intervals ({n-1} degrees of freedom) are ${bounds(G)}$ for $G$, ${bounds(R)}$ for $R$ and ${bounds(H)}$ for $D$. We inspected interim results. These descriptive intervals do not adjust for those inspections.")
    par('The positive Waterbirds',r'The follow-up measures ranking gain without ESS calibration. Sampling, augmentation, reference use and duration change together, so we cannot isolate which change affects the gain or extrapolate to NICO++.')
    par(r'At $\rho=.43$ the 10.65',rf"At $\rho=.43$ the 10.65-point CE gain combines a 5.16-point macro improvement $[3.93,6.40]$ with a 5.48-point gap reduction $[2.93,8.03]$, up to rounding. For $D$ the terms are 0.07 and $-0.67$. Under released settings, the macro gain is ${M['mean']:.2f}$ ${bounds(M)}$ and the gap contribution is ${G['mean']-M['mean']:.2f}$, together accounting for the ${G['mean']:.2f}$-point WGA gain.")
    par('In the four-seed',rf"Under released settings, $A-B$ averages ${g[1]:+.2f}$ for landbirds on water and ${g[2]:+.2f}$ for waterbirds on land. The aligned groups change by ${g[0]:+.2f}$ and ${g[3]:+.2f}$ points (Fig.~3).")
    start=s.index(r'\node[anchor=base west',s.index('rectangle (440,71)'))
    end=s.index(r'\end{tikzpicture}',start)
    bars=[]
    for i,(name,val) in enumerate(zip(['Landbirds on land','Landbirds on water','Waterbirds on land','Waterbirds on water'],g)):
        y=14+16*i;w=val*min(16,144/max(map(abs,g)))
        bars.extend([rf'\node[anchor=base west,inner sep=0pt,outer sep=0pt,font=\small] at (6,{y}) {{{name}}};',rf'\fill[{"c1" if val>=0 else "c4"}] ({242+min(w,0):.2f},{y-7}) rectangle ++({abs(w):.2f},8);',rf'\node[anchor=base east,inner sep=0pt,outer sep=0pt,font=\small\bfseries] at (433,{y}) {{${val:+.2f}$}};'])
    s=s[:start]+'\n'.join(bars)+'\n'+s[end:]
    par(r'\caption{Group accuracy changes',rf'\caption{{Group accuracy changes from $B$ to $A$ in the Waterbirds follow-up. Bars average {n} paired changes at validation-selected checkpoints in percentage points. We calculate WGA separately for each fit before averaging.}}')
    rep('The released-settings follow-up covers four Waterbirds seeds with a reimplemented loop.',f'The follow-up covers {n} Waterbirds seeds in a reimplemented loop with overlapping reference and selection sets.')
    rep('A matched shuffle separates how often examples recur from which images receive those draws.',r'A matched shuffle preserves the distribution of repetition counts for training records within each group while changing which records recur. Realized coverage may differ across runs.')
    rep('including all four completed Waterbirds seeds under released POTER settings.',rf'with a separate estimate of ${G["mean"]:+.2f}$ points in the {n}-seed Waterbirds follow-up.')
    if n==5:rep(r'Discussion draft $\cdot$ Waterbirds follow-up in progress','Anonymous Institution')
    par('Three distinct probabilities',r'With six assignments, $a=72$ and $f=60$, four other scores of 60 give a shuffle mean of $(72+60+4\times60)/6=62$ and gain $+10$. Four scores of 81 give 76 and $-4$ for the same endpoint gap. For $m=2$, $G=R$. With one assignment all contrasts vanish.')
    par('Choose group labels',r'Fix groups, references, probabilities, recipe, seeds, selection rule and metrics. Save $A$, $F$ and each $B$ by seed. Verify equal sorted lists within groups.')
    par('Fit a fresh model',r'Retrain for each assignment and seed, sharing shuffles across recipes. At each validation-selected checkpoint record test accuracies by group and their minimum.')
    par('For multiple shuffles',r'Average the $B$ minima within seed before computing (3). We estimate a joint average over paired streams. A shared seed identifier alone cannot establish the independence assumed in Sect.~4.2.')
    par('With $k$ shuffles',r'Each seed needs $k+2$ fits for $k$ shuffles. Shuffling takes linear time and requires no new transport solve.')
    par('We specified Waterbirds',r'We specified Waterbirds CE $R$ at .43 before fitting. For NICO++ ResNet CE we require the lower paired 95\% bound to exceed zero for $R$, then for $D$, and always report $G$. We fixed this order before training and again before adding shuffles, knowing earlier findings. We scored locked NICO++ fits before the final Waterbirds block, earlier than planned.')
    par('Spawrious uses a previously',r'Spawrious uses an explored allocation with fresh OT weights and 30 new fits. We locked all 15 checkpoints per objective before either test evaluation. The 800-image audit split never selects models. All other contrasts are exploratory. There was no external preregistration.')
    path=out/('Who_Gets_the_Weight_P11_'+('5seeds' if n==5 else 'Interim')+'_Overleaf.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('main.tex',s)
        for f in ['layout.tex','llncs.cls','references.bib','splncs04.bst']:z.write(Path(template)/f,f)
    return path
if __name__=='__main__':
    base=Path(__file__).resolve().parents[3];out=base/'P11'
    path=article(base/'P10/LNCS',out/'audit/ABF',out)
    with zipfile.ZipFile(path) as z:z.extractall(out/'LNCS')
