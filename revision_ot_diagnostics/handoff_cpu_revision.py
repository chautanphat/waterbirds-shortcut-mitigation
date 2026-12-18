"""Reproduce lower-tail summaries, paired uncertainty and validation ties on CPU."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'revision_ot_diagnostics'
OUT = HERE / 'evidence'
PAPER = ROOT / 'paper_ot_diagnostics'

def inputs():
    p = HERE / 'p1_runs'
    return [
        ('RV truck-rare', .5853658536585366, p/'block_c_bundle/runs/block_c_8x_truck_rare', 'C1_global_nom_dro', p/'block_c_bundle/runs/block_c_8x_truck_rare', 'C2_global_match_dro'),
        ('RV car-rare', .5853658536585366, p/'block_a_cplus_bundle/runs/block_cplus_8x_car_rare', 'CP1_global_nom_dro', p/'block_a_cplus_bundle/runs/block_cplus_8x_car_rare', 'CP2_global_match_dro'),
        ('NICO++ B2', 8/15, HERE/'extracted/nico_b2_e1/runs', 'nominal', HERE/'extracted/nico_b2_e1/runs', 'matched'),
        ('NICO++ parent', 36/(9717*np.sum(1/np.array([3232,1658,836,1161,1390,1440]))), ROOT/'results/dual_chi2/external_nicopp95', 'A6_global_ess_dro', ROOT/'results/dual_chi2/external_nicopp95_gateb1', 'B1_4_global_matched_dro')]

def main():
    summaries, contrasts, ties = [], [], []
    for name, ceiling, ndir, nom, mdir, mat in inputs():
        frames, reference = [], None
        for base, arm in [(ndir,nom),(mdir,mat)]:
            for seed in (1,2,3):
                folder = base/f'{arm}_s{seed}'
                f = pd.read_csv(folder/'test_predictions.csv').set_index('img_id',verify_integrity=True).sort_index()
                labels = f[['y_true','group_id']]
                if reference is None: reference = labels
                assert reference.equals(labels), name
                frames.append(f.y_true.eq(f.y_pred).to_numpy())
                v = pd.read_csv(folder/'val.csv')
                ties.append(dict(allocation=name,arm=arm,seed=seed,epochs=len(v),unique_wga=v.val_wga.nunique(),max_wga=float(v.val_wga.max()),epochs_tied_at_max=int(v.val_wga.eq(v.val_wga.max()).sum())))
        correct = np.array(frames,dtype=float)
        groups = list(reference.groupby('group_id',sort=True).indices.values())
        observed = np.sort(np.stack([correct[:,g].mean(1) for g in groups]),axis=0)
        rng = np.random.default_rng(20261208)
        boot = {k:[] for k in (1,4,8)}
        for start in range(0,10000,250):
            draws = np.stack([rng.multinomial(len(g),np.ones(len(g))/len(g),size=250) @ correct[:,g].T/len(g) for g in groups])
            draws.sort(axis=0)
            for k in boot:
                z=draws[:k].mean(0)
                boot[k].extend(100*(z[:,3:]-z[:,:3]).mean(1))
        for i,method in enumerate(['Nominal','Matched']):
            sl=slice(i*3,(i+1)*3)
            # Archived parent sampler diagnostics do not contain per-image p here.
            relative=.43/ceiling if i==0 else .43
            probs=(ndir/f'{nom}_s1' if i==0 else mdir/f'{mat}_s1')/'sampling_probabilities.csv'
            if probs.exists():
                a=pd.read_csv(probs).p.to_numpy(); relative=1/(a@a)/(len(a)*ceiling)
            summaries.append(dict(allocation=name,ceiling=ceiling,method=method,relative_ess=relative,ess_basis='saved probabilities' if probs.exists() else 'target (not independently recomputed)',wga=100*observed[0,sl].mean(),wga_sd=100*observed[0,sl].std(ddof=1),worst4=100*observed[:4,sl].mean(),worst4_sd=100*observed[:4,sl].mean(0).std(ddof=1),avg=100*correct[sl].mean()))
        for k in boot:
            z=observed[:k].mean(0)*100; delta=z[3:]-z[:3]
            half=t.ppf(.975,2)*delta.std(ddof=1)/np.sqrt(3)
            lo,hi=np.quantile(boot[k],[.025,.975])
            contrasts.append(dict(allocation=name,metric={1:'WGA',4:'Worst-4',8:'Worst-8'}[k],deltas=json.dumps(delta.tolist()),mean=delta.mean(),sd=delta.std(ddof=1),seed_lo=delta.mean()-half,seed_hi=delta.mean()+half,image_lo=lo,image_hi=hi,bootstrap_scope='within-group images; fixed fits; RV source dependence not modeled'))
    pd.DataFrame(summaries).to_csv(OUT/'handoff_main_results.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'handoff_lower_tail.csv',index=False)
    for folder in (HERE/'extracted/nico_b2_e2/runs').glob('*_s*'):
        v=pd.read_csv(folder/'val.csv')
        ties.append(dict(allocation='NICO++ B2 search',arm=folder.name,seed=int(folder.name[-1]),epochs=len(v),unique_wga=v.val_wga.nunique(),max_wga=float(v.val_wga.max()),epochs_tied_at_max=int(v.val_wga.eq(v.val_wga.max()).sum())))
    pd.DataFrame(ties).to_csv(OUT/'handoff_validation_ties.csv',index=False)
    lines=[r'\begin{table}[tbp]\centering\small',r'\caption{Core allocation comparisons at fixed Fast-DRO loss. Test percentages are three-seed means; $\pm$ is sample SD. ESS is relative to the attainable ceiling. Parent ESS entries marked $^*$ are target-implied values; the other entries are recomputed from saved probabilities.}\label{tab:unified}',r'\begin{tabular}{@{}llrrrr@{}}\toprule',r'Allocation / ceiling & Sampler & $E/E_{\max}$ & WGA & Worst-4 & Avg \\\midrule']
    for row in summaries:
        flag='^*' if row['allocation']=='NICO++ parent' else ''
        lines.append(f"{row['allocation']} / {100*row['ceiling']:.1f}\\% & {row['method']} & ${100*row['relative_ess']:.1f}{flag}$ & ${row['wga']:.2f}\\pm{row['wga_sd']:.2f}$ & ${row['worst4']:.2f}\\pm{row['worst4_sd']:.2f}$ & {row['avg']:.2f} \\")
        lines[-1] += '\\'
    lines += [r'\bottomrule\end{tabular}\end{table}']
    (PAPER/'sections/05_unified_table.tex').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame(contrasts).round(3).to_string(index=False))

if __name__=='__main__': main()
