from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'paper_ot_diagnostics'; H=ROOT/'revision_ot_diagnostics'
f=P/'sections/08_appendix.tex'; s=f.read_text(encoding='utf-8')
start=s.index('\\begin{table}'); end=s.index('\\end{table}',start)+len('\\end{table}')
df=pd.read_csv(H/'evidence/p1_verified_summary.csv')
names={'poter_tuned_f0p30':r'Fixed $\alpha=0.30$', 'B1_erm':'ERM','B2_poter_a010':r'Fixed $\alpha=0.10$','B3_global_ess_dro':'Global ESS','B4_perclass_dual':'Per-Class','C1_global_nom_dro':'Nominal','C2_global_match_dro':'Matched','C3_perclass_dual':'Per-Class','CP1_global_nom_dro':'Nominal','CP2_global_match_dro':'Matched','CP3_perclass_dual':'Per-Class'}
pieces=[]
for i,(blocks,title) in enumerate([(['block_a_moderate_s1','block_b_hard_disjoint'],'Moderate (first row) and disjoint Hard'),(['block_c_8x_truck_rare'],'Disjoint truck-rare'),(['block_cplus_8x_car_rare'],'Disjoint car-rare')]):
    d=df[df.block.isin(blocks)]
    if d.empty:
        if i==0: d=df[~df.block.str.contains('8x')]
    lines=[r'\begin{table}[tbp]\centering\small',f'\\caption{{{title}: seed-level confirmation results. Test metrics use the best-validation checkpoint.}}'+(r'\label{tab:app_p1_seeds}' if i==0 else ''),r'\begin{tabular}{@{}lrrrrrr@{}}\toprule',r'Sampler & Seed & Epoch & Val WGA & Test Avg & WGA & Worst-4 \\\midrule']
    for r in d.itertuples():
        lines.append(f'{names[r.method]} & {r.seed} & {r.best_epoch} & {r.val_wga_pct:.2f} & {r.recomp_avg_pct:.2f} & {r.recomp_wga_pct:.2f} & {r.recomp_worst4_pct:.2f} '+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}']; pieces+=lines
s=s[:start]+'\n'.join(pieces)+s[end:]
s+=r'''
\begin{figure}[tbp]\centering
\includegraphics[width=\linewidth]{figures/b2_score_sweep.pdf}
\caption{CPU-only sweep on frozen NICO++ B2 scores, $\tau=0.10,0.15,\ldots,0.70$. Red shading marks targets algebraically infeasible for Nominal. The band gives the minimum and maximum within-class relative ESS. Conflict enrichment is total conflicting draw mass divided by its training inventory share. These curves measure samplers, not accuracy after training.}\label{fig:b2_sweep}
\end{figure}
'''
f.write_text(s,encoding='utf-8')
f=P/'sections/05_unified_table.tex'; s=f.read_text(encoding='utf-8').replace(r'\centering\small',r'\centering\scriptsize\setlength{\tabcolsep}{3pt}').replace('RV truck-rare / 58.5', 'Truck-rare / 58.5').replace('RV car-rare / 58.5','Car-rare / 58.5').replace('NICO++ parent / 84.5','NICO parent / 84.5'); f.write_text(s,encoding='utf-8')
f=H/'generate_p3_figures.py'; s=f.read_text(encoding='utf-8')
for a,b in [('disjoint Blk B','disjoint'),('8x Clean Blk C+','8x Car-rare'),('8x Clean Blk C','8x Truck-rare'),('Blk C+ Last-Ep300 mean (diag.)','Car-rare last-epoch mean'),('960/420, P1','960/420'),('(a) Too Sharp: Multi-Class Concentration Collapse','(a) Fixed sharpness across datasets'),(r'(b) Too Flat: 8$\times$ Block C ($n=[500,375,125,1000]$) Over-Flattening',r'(b) Attainable ESS on truck-rare'),('(a) Paired Seed-Level WGA Within Each Independent Manifest (No Cross-Manifest Curve)','(a) Paired WGA within each allocation'),('(b) Achieved Within-Class ESS Spread: Global Nominal Over-Flattens All 4 Classes at 8x','(b) Within-class ESS range'),('Block C Test WGA (%)','Truck-rare WGA (%)'),('(c) Block C (Disjoint 8x):','(c) Truck-rare (disjoint):'),('(a) Hard FG-Source Coverage Gain (pp)','(a) Foreground coverage (pp)'),('(b) Hard Paired Acc Shift (pp)','(b) Group accuracy change (pp)')]: s=s.replace(a,b)
f.write_text(s,encoding='utf-8')
print('Tables regenerated from CSV; figure labels revised.')
