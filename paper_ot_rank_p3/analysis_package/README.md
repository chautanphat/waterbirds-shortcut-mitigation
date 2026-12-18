# Who Gets the Weight?

This companion covers 180 ResNet-50 training runs, including ten repeat shuffle controls. It reproduces evaluation from saved predictions, without a GPU, images or trained weights. Run commands from the directory containing this file. Use Python 3.10 or later, the scientific packages in analysis/requirements.txt, Pillow and a matching PyTorch and torchvision installation. The follow-up workers import training dependencies even in merge mode. Keep Python assertions enabled.

## Reproduce the results

1. Run `python analysis/recompute.py` and `python analysis/figures.py` for the 100 original OT fits. The four figures correspond to Figures 1, 3, 4 and 5. The audit folder documents duplicate and solver checks.
2. Run `python knn/replay.py` for the 30 matched nearest-neighbor fits in Section 7. This checks the two archives and regenerates six tables.
3. Run `python waterbirds/replay.py` for the 30 Waterbirds fits in Section 8. This verifies the two input archives, repeats checkpoint selection, regenerates 10,000 paired image resamples and checks all six tables against waterbirds/results.
4. Run `python overview.py` to regenerate Figure 2 from the paired seed differences in the three results directories and check the Waterbirds decomposition in Eq. (9).

5. Run `python coefficient_audit/check.py` for the 20 NICO++ OT runs in Section 9. This independent check uses NumPy, pandas and SciPy. It recomputes the group minima and all paired contrasts directly from the four archives. The ten B runs reproduce the shuffle predictions in the nearest-neighbor study at both the selected and final checkpoints. Keep these studies separate.

## Read the coefficient study

In coefficient_audit/results, per_fit.csv and contrasts.csv give Table 10 and the seed-level values. The stage e100 refers to the end of epoch 100. The selected checkpoint maximizes validation WGA, then micro accuracy, then favors the earliest epoch. For each stage, U is cumulative. Q5_uniform_pp and Q5_coeff_pp measure the uniform and actual shares on identical sampled batches over valid optimizer steps. Seed intervals use the paired t statistic with four degrees of freedom. They condition on the images. All P3 comparisons are exploratory.

The input files contain the validation histories, selected and fixed test predictions, and each training draw in trace.npz. The arrays idx, loss and v use epoch and draw as axes. The idx array indexes ids, g, quantile and the assigned probabilities in protocol/assignments.npz. Each epoch consists of 42 batches of 128 draws plus one batch of 24. The skip mask marks updates excluded from coefficient accounting. The batch objective derivative v is the loss coefficient before multiplication by the parameter gradient.

To also regenerate the large per-image CSV files, set P3_INPUT to the absolute path of coefficient_audit/inputs and P3_WORK to an empty output directory. From the package root run `python coefficient_audit/protocol/worker.py merge 1` with the training imports installed. No photographs or model weights are required for the merge.

## Read the Waterbirds results

Use stage best for the checkpoint chosen on validation. Stage last is the final training epoch. Table 8 averages per-fit WGA in metrics_per_seed.csv. Its contrasts and intervals come from contrasts.csv with metric wga. R_CE is the single primary Waterbirds contrast. G compares A with B, R compares B with F and I subtracts CE from Fast-DRO. Differences use the full precision values. The seed intervals and the fixed-model image intervals in bootstrap_summary.csv describe different sources of uncertainty.

For Table 9, take the CE jobs in group_metrics.csv and average accuracy by group and arm. Group IDs 0 through 3 follow the table row order. Overall accuracy is avg in metrics_per_seed.csv. For Eq. (9), select the lowest B group within each seed, compute the A gain on that group and subtract its gap above the A minimum. The group receiving the minimum can change.

The protocol directory contains the frozen sampling vectors, split manifest, assignment code, and pre-training analysis plan. All 30 jobs completed. One mixed-precision optimizer update was skipped in FastDRO_F_41005 at zero-based epoch 63. All jobs remain in the analysis.
