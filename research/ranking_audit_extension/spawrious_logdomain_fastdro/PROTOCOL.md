# Spawrious log-domain FastDRO rerun

Paired to the log-domain CE experiment. The archived float32 results are historical only. Expected ESS ceiling is 1,170.7317 and target ESS is 503.4146 at rho = 0.43.

* Keep the archived custom allocation and record order. Verify 2,000 training records (125, 375, 500, 1,000), 240 references, 160 selection, 800 audit and 1,600 test records, no file or decoded pixel overlap.
* Reuse frozen ResNet-50 ImageNet-1K V1 features. Recompute class-wise OT in double precision with log-domain Sinkhorn, epsilon 0.03 times the mean squared Euclidean cost and both marginal L1 errors below 1e-10.
* Standardize potentials within class by median and MAD. Calibrate a shared temperature at ESS / class-constrained ceiling = 0.43 with clipping at 20 and equal class mass after normalization.
* Freeze A, B and F after normalization. For B use a fixed within-group permutation per seed throughout training. For F reverse within each group with stable record-ID ties. Check exact sorted probability lists in each group before training.
* Run ResNet-50 FastDRO (chi-square radius 0.5 on per-example cross-entropy) for seeds 41001 through 41005, all three arms per seed, 100 epochs of 2,000 independent draws with replacement. Use the revised NICO++ recipe and random streams. Save per-seed draw digests, configuration, sampler diagnostics, and model selection history separately from R6 and CE.
* Select by validation WGA, then validation accuracy, then earliest epoch. Lock selections before evaluating test. Report epoch 100 separately. Keep the audit split separate.
* For each fit take the minimum of all 16 group accuracies before computing G = A - B, R = B - F, D = R - G. Report all five paired differences and two-sided 95% t intervals (4 df). This is a follow-up with known historical results.

* For the optional paired analysis, verify draw hashes before computing FastDRO minus CE changes in R, G and D per seed. Only compare matching stages and splits.
