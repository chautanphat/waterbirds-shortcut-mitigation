# Who Gets the Weight? — Analysis companion

This package evaluates the saved runs. Its main comparisons cover 60 latest fits and the 30 earlier Waterbirds fits at ESS fraction .43. No photographs, trained weights or GPU are needed for the four CPU commands below. Use Python 3.10+ with NumPy, pandas, SciPy and Matplotlib. Keep assertions enabled.

## Reproduce manuscript numbers

Run these commands at the archive root, in order.

    python waterbirds.py
    python nico_sensitivity.py P4ABC_joint protocol
    python verify.py
    python figures.py

The first two commands check alignment and paired results and recreate the conditional image intervals with 10,000 resamples. The third checks the protocol files against their recorded hashes, verifies the permutations and recomputes all per-group accuracies, WGA, overall accuracy and Worst-4 from the latest test predictions. It checks the derived contrasts against the release, adds the earlier .43 Waterbirds metrics and writes two LaTeX tables under tables/. The last command generates all three manuscript figures under figures/. Place those files in the corresponding directories of the separate Overleaf project to update the source. Do not count the .43 CE predictions twice.

## Index

* protocol/ contains fixed sampling probabilities, the full manifests, the active NICO++ split, the locked study design, job matrix, worker and merger. P4A is NICO++ ResNet, P4B is NICO++ ConvNeXt and P4C is Waterbirds .70. The numeric class and context indices are zero-based. The original worker expects the Kaggle training environment, source images, model weights and separate GPUs.
* P4ABC_joint/ contains the original merged per-fit, per-group and contrast tables, selected and epoch-100 predictions, checkpoint audit and hashes of the four original result files. In metrics.csv filter test=primary and stage=selected for the main endpoint. Q5 fields give the archived uniform and Fast-DRO shares. U is their difference. Image-level model uncertainty and seed uncertainty are assessed separately.
* P2_CE/ is an aligned subset of the .43 baseline for the paired CE concentration check. Waterbirds_paired.csv uses the direction .70 minus .43. NICO_paired_sensitivity.csv contains both the main and unique sets. leave_one_seed_out.csv is an auxiliary sensitivity summary.
* historical/analysis/ contains the 100 original fits and a separate recompute.py. historical/audit/ describes the post hoc duplicate and numerical checks. historical/knn/ and historical/waterbirds/ contain the earlier raw outputs and replay scripts, which additionally import PyTorch, torchvision and Pillow. historical/coefficient_audit/results/ contains the earlier 20-execution coefficient summaries and holdout arrays, including ten repeat controls.

## Scope

Full training histories, raw step traces and model checkpoints from the latest runs are omitted. Rechecking checkpoint selection or deriving the loss coefficients from individual updates requires the four raw archives identified in P4ABC_joint/sources.csv. With those archives, call protocol.merge.combine with three pathlib.Path arguments pointing to protocol/, the source ZIP directory and an empty work directory. The present archive can verify prediction metrics and compute contrasts from the saved coefficient summaries. It cannot independently re-extract features or verify duplicate images without the datasets. The study sequence and timing deviation are described in the supplement.
