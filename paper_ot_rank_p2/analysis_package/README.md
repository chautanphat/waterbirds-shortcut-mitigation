# Who Gets the Weight?

This companion covers 160 ResNet-50 fits. It reproduces evaluation from saved predictions, without a GPU, images or trained weights. Run commands from the directory containing this file. Use Python 3.10 or later, the scientific packages in analysis/requirements.txt, Pillow and a matching PyTorch and torchvision installation. The follow-up workers import training dependencies even in merge mode. Keep Python assertions enabled.

## Reproduce the results

1. Run `python analysis/recompute.py` and `python analysis/figures.py` for the 100 original OT fits. The four figures correspond to Figures 1, 3, 4 and 5. The audit folder documents duplicate and solver checks.
2. Run `python knn/replay.py` for the 30 matched nearest-neighbor fits in Section 7. This checks the two archives and regenerates six tables.
3. Run `python waterbirds/replay.py` for the 30 Waterbirds fits in Section 8. This verifies the two input archives, repeats checkpoint selection, regenerates 10,000 paired image resamples and checks all six tables against waterbirds/results.
4. Run `python overview.py` to regenerate Figure 2 from the paired seed differences in the three results directories and check the Waterbirds decomposition in Eq. (9).

## Read the Waterbirds results

Use stage best for the checkpoint chosen on validation. Stage last is the final training epoch. Table 8 averages per-fit WGA in metrics_per_seed.csv. Its contrasts and intervals come from contrasts.csv with metric wga. R_CE is the single primary Waterbirds contrast. G compares A with B, R compares B with F and I subtracts CE from Fast-DRO. Differences use the full precision values. The seed intervals and the fixed-model image intervals in bootstrap_summary.csv describe different sources of uncertainty.

For Table 9, take the CE jobs in group_metrics.csv and average accuracy by group and arm. Group IDs 0 through 3 follow the table row order. Overall accuracy is avg in metrics_per_seed.csv. For Eq. (9), select the lowest B group within each seed, compute the A gain on that group and subtract its gap above the A minimum. The group receiving the minimum can change.

The protocol directory contains the frozen sampling vectors, split manifest, assignment code, and pre-training analysis plan. All 30 jobs completed. One mixed-precision optimizer update was skipped in FastDRO_F_41005 at zero-based epoch 63. All jobs remain in the analysis.
