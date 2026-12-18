# P4ABC · Paper 1 · 15 December 2026

All four result archives passed the original joint merger, including the checkpoint rule over 6,000 validation epochs, paired sampling checks on NICO++ and holdout ID checks. The earlier interim NICO++ analysis preceded Part 4 at author request, differing from the planned timing. NICO++ metrics, contrasts and audits were unchanged in the full merge. No new tuning. P4A, P4B and P4C total 60 fits. 58 AMP updates were skipped in NICO++ and zero on Waterbirds. P2 provides a historical comparison and must not be counted again.

## Reading the results

The PDF summarizes the decision in Vietnamese. P4ABC_joint/contrasts.csv gives WGA, Worst4, overall accuracy and Q5 comparisons. The primary NICO test has 1792 rows with 1788 unique. The Waterbirds test uses the official 5794 images. The selected checkpoint maximizes validation WGA then validation overall, then favors the earliest epoch. e100 is a sensitivity analysis. A is original, B a fixed shuffle within groups and F reversed. The five seeds are paired. D = R - G.

Waterbirds_paired.csv includes the difference between ESS ratios 0.70 and 0.43 under CE on identical test images and seed IDs. Intervals in seed_lo/hi are paired t intervals. The separate image_lo/hi ranges use 10000 shared image resamples within group at fixed fitted models and do not cover model uncertainty. Waterbirds_groups.csv group codes are 0 landbird/land, 1 landbird/water, 2 waterbird/land, 3 waterbird/water. The original ordering and total probability of each group were retained in the within-group contraction. This changes coverage and other aspects of the probabilities. Only two concentrations were compared.

NICO_paired_sensitivity.csv contains separate image and seed checks. Leave_one_seed_out.csv is exploratory, using four paired differences each time and t with three degrees of freedom. It cannot isolate shuffle variability. P4A selected CE R and then D are the planned sequential contrasts. Treat P4B, P4C and additional comparisons as exploratory. The classifier and optimizer both changed for P4B.

## Replay

Using Python 3.10+, NumPy, pandas, SciPy, and matplotlib from the unpacked directory, run python waterbirds.py, python nico_sensitivity.py P4ABC_joint protocol and python decision.py. P2_CE includes the P2 reference predictions and its manifest. No photographs or GPUs are needed. The PDF interpretation applies to these fixed cohorts only.

To rerun the locked merge with the four original result ZIPs, use protocol/merge.py function combine with three pathlib.Path arguments for protocol, the folder of original ZIPs, and an empty work directory. The four source ZIPs are identified by P4ABC_joint/sources.csv and are not duplicated here.
