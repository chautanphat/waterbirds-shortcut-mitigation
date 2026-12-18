"""One-time editorial migration; run only against the pre-handoff source snapshot."""
from pathlib import Path
import re
P=Path(__file__).resolve().parents[1]/'paper_ot_diagnostics'
main=(P/'main.tex').read_text(encoding='utf-8')
a=main.index('% === Double-Blind'); b=main.index('\\maketitle',a)
main=main[:a]+r'\author{Anonymous Author(s)}'+'\n'+r'\authorrunning{Anonymous Author(s)}'+'\n'+r'\institute{Anonymous Institution}'+'\n'+main[b:]
(P/'main.tex').write_text(main,encoding='utf-8')
for f in (P/'sections').glob('*.tex'):
    s=f.read_text(encoding='utf-8')
    for old,new in [('Block~C+','RV car-rare'),('Block~C','RV truck-rare'),('Block~B','RV-Hard disjoint'),('Block~A','RV-Moderate'),('Block C+','RV car-rare'),('Block C','RV truck-rare'),('Blk~C+','RV car-rare'),('Blk~C','RV truck-rare'),('P1 confirmation runs','disjoint confirmation runs'),('P1 Results','confirmation results'),('P1 Runs','confirmation runs'),('P1 Seed','confirmation seed'),('P1 Hard','disjoint Hard'),('P1 Results','confirmation results'),('P1 verification','disjoint verification'),('P1 confirmation','disjoint confirmation'),('P1,','confirmation,'),(', P1',', confirmation'),('P1)','confirmation)'),('new P1','new confirmation'),('all 31 P1','all 31 confirmation'),('RV-Moderate–B','Moderate and Hard')]:
        s=s.replace(old,new)
    s=s.replace(r'\texttt{proposed\_validation\_split.csv}', 'the recorded source-disjoint partition')
    s=re.sub(r'\\texttt\{(?:CP1|C1|B3)\\_global\\_nom(?:inal)?\\_dro\}', 'Global Nominal', s)
    s=re.sub(r'\\texttt\{(?:CP2|C2)\\_global\\_match\\_dro\}', 'Global Matched', s)
    s=re.sub(r'\\texttt\{(?:CP3|C3)\\_perclass\\_dual\}', 'Per-Class', s)
    s=s.replace(r'\texttt{poter\_tuned\_f0p30}',r'Fixed $\alpha=0.30$')
    s=s.replace(r'\texttt{B1\_erm}', 'ERM').replace(r'\texttt{B2\_poter\_a010}',r'Fixed $\alpha=0.10$').replace(r'\texttt{B4\_perclass\_dual}', 'Per-Class')
    f.write_text(s,encoding='utf-8')
app=P/'sections/08_appendix.tex'; s=app.read_text(encoding='utf-8')
start=s.index('\\begin{figure}',s.index('Adjusted average accuracy on Waterbirds.'))
figure=s[start:]; s=s[:start]
s=s.replace('From the repository root, regenerate the conflict-mass figure and group diagnostics with\n{\\small\n\\begin{verbatim}\npython revision_ot_diagnostics/audit_conflict_mass.py\n\\end{verbatim}\n}', 'The accompanying artifact contains scripts and manifests for reproducing the numerical audits. Independent reconstruction from the original licensed source images remains to be validated; no public anonymous repository is claimed here.')
app.write_text(s,encoding='utf-8')
math=P/'sections/04_math_analysis.tex'; s=math.read_text(encoding='utf-8'); s=s.replace('\\subsection{Relation to Pearson',figure+'\n\\subsection{Relation to Pearson'); math.write_text(s,encoding='utf-8')
results=P/'sections/05_results.tex'; s=results.read_text(encoding='utf-8')
s=s.replace('\\label{sec:results}',r'\label{sec:results}'+'\n'+r'\input{sections/05_unified_table}')
s+=r'''

\paragraph{Lower-tail accuracy and conditional uncertainty.}
We recomputed Worst-4 and Worst-8 by sorting group accuracies separately in each fitted model, then pairing seeds. Matched minus Nominal Worst-4 changes on truck-rare are $[5.00,5.00,7.22]$ points (mean $5.74$, sample SD $1.28$, paired 95\% $t$ interval $[2.55,8.93]$). On B2 they are $[3.50,3.00,3.50]$ (mean $3.33$, interval $[2.62,4.05]$). Car-rare gives $+2.59$ points with interval $[-16.73,21.92]$, and the NICO++ parent gives $-0.17$ with interval $[-1.60,1.27]$. Thus lower-tail improvement is clearest on truck-rare and B2. Worst-8 mean changes are $+4.12,+0.09,+2.00,0.00$ points on truck-rare, car-rare, B2 and parent, respectively.

We also resampled test images within groups 10,000 times, sharing draws across methods and seeds and recomputing the lowest four groups in every replicate. Worst-4 percentile intervals are $[2.78,7.69]$, $[-0.65,4.91]$, $[0.00,5.50]$ and $[-1.17,1.00]$ points in the same order. These exploratory image intervals condition on the fitted models. On RoadVehicles they additionally ignore dependence between composites sharing source images and must not be interpreted as source-cluster uncertainty. Neither these intervals nor seed intervals account for selecting endpoints after observing results.

\paragraph{Comparison with head retraining.}
On the parent NICO++ split, DFR and AFR obtain 62.00\% and 67.33\% WGA by fitting a head on validation-derived data with frozen features. Matched OT with Fast-DRO obtains 59.33\% through end-to-end training-distribution reweighting. The higher head-retraining scores are relevant alternatives, with a distinct use of validation supervision. Our calibration analysis concerns the interpretation of a prescribed concentration in class-balanced OT, and does not establish superiority over those alternatives.

\begin{table}[tbp]\centering\small
\caption{NICO++ parent context. All entries use validation labels for selection; Ref denotes the conflicting OT reference, Head denotes validation-based head fitting, and Train denotes training-group supervision.}\label{tab:compact_context}
\begin{tabular}{@{}llr@{}}\toprule
Method & Extra group supervision & Test WGA (\%) \\\midrule
ERM & None & 32.67 \\
Fixed-$\alpha$ OT (CE) & Ref & 32.67 \\
Matched OT + Fast-DRO & Ref & 59.33 \\
DFR / AFR & Head & 62.00 / 67.33 \\
GroupDRO & Train & 68.67 \\\bottomrule
\end{tabular}\end{table}
'''
results.write_text(s,encoding='utf-8')
lim=P/'sections/07_limitations_conclusion.tex'; s=lim.read_text(encoding='utf-8'); s=s.replace('\\paragraph{Conclusion.}',r'''
\paragraph{Practitioner protocol.}
\begin{itemize}
\item Before training, compute $E_{\max}$ from class counts and prescribed masses, and check both algebraic and score-mapping feasibility.
\item For model selection, compare a declared normalized target with a fixed-budget local temperature search. Report validation group sizes and ties. Our single source--destination comparison does not justify a universal group-size threshold for choosing between these procedures.
\item Report achieved $E/E_{\max}$, the range of $e_y$, conflict-mass enrichment where groups are known, WGA and Worst-4 together with paired variability.
\end{itemize}

\paragraph{Conclusion.}'''); lim.write_text(s,encoding='utf-8')
abstract=P/'sections/00_abstract.tex'; s=abstract.read_text(encoding='utf-8'); s=s.replace('The resulting fraction measures aggregate within-class concentration and also characterizes a validation-tuned sampler.',r'Under uniform class masses, $E_{\max}/N=\mathrm{HM}(n)/\mathrm{AM}(n)$. The normalized fraction characterizes within-class concentration, including for a validation-tuned sampler.'); s=s.replace('Each comparison uses three paired seeds;', 'Worst-4 also improves on truck-rare and the NICO++ subset, with mixed evidence on the other allocations. Each comparison uses three paired seeds;'); abstract.write_text(s,encoding='utf-8')
print('Editorial changes applied')
