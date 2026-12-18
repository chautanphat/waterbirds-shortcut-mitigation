# Matched nearest-neighbor follow-up (Section 7)

Run python replay.py with Python 3.10+, torch, torchvision, Pillow, numpy, scipy and pandas. The script verifies both original part archives, all validation histories and selected epochs, regenerates the six CSV tables and compares them with results/. It uses the embedded assignment vectors and no photographs. The original 100 fits and numerical audit are described in the other directories.

Table 7 uses best, wga in contrasts.csv and mean per-fit WGA in metrics_per_seed.csv. For group means join group_metrics.csv on job and average selected accuracies across seeds for groups 34 (landways/water) and 23 (airways/autumn). The image intervals condition on the fitted models. The paired seed intervals condition on the test images. Raw photographs, feature cache and model weights are excluded.
