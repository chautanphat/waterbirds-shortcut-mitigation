# Who Gets the Weight?

This companion reproduces the evaluation and figures in the paper from the completed models' predictions. It requires no GPU, images, network access or trained checkpoints to run once the Python packages are installed. It does not retrain the models.

## Reproduction

Run these commands from the folder containing this file in a Python environment with the dependencies in requirements.txt.

```
python recompute.py
python figures.py
```

The first command verifies the original and reversed assignments, reconstructs the intermediate permutations from A and B, checks the exact probability multiset of every group, and writes six CSV files. The second reads those summaries and the archived arrays, and writes four vector PDFs to the adjacent figures directory. The included tables are the results of a successful run. The versions in requirements.txt match the analysis environment. Floating-point handling at rank ties can affect exact reproduction on other platforms.

## Arrays

The compressed NumPy archives Spawrious.npz and NICO_B2.npz contain no photographs or original file paths. Read them with numpy.load using allow_pickle=False. The common order of loss functions is CE, Fast-DRO. The common order of assignments is F, Neg, B, Pos, A. The five seeds run from 41001 through 41005.

- p has axes seed, assignment, training image. The probability vectors are shared across objectives.
- train_group indexes the class and context of each training image using the classes and context arrays, which contain one entry per group.
- test has axes objective, seed, assignment, group, image within group. Entries record whether the selected classifier was correct. The last two axes are aligned across all fits of a given dataset.
- validation_audit has the same layout for a separate set of Spawrious images. These are distinct from the checkpoint selection images.

## Output guide

| File | Contents |
|---|---|
| sampler.csv | Unweighted mean of group Spearman correlations, TV from A, ESS and expected unique images per epoch |
| by_seed.csv | WGA, Worst-4, overall and leave-one-class-out accuracies in percent |
| contrasts.csv | Within-seed differences in points, means and two-sided 95% Student intervals over five seeds |
| groups.csv | Per-group inventory, sampling mass, mean accuracy and frequency of attaining the minimum including ties |
| switch.csv | Change on landways/water and distance from the new minimum for NICO++ CE, comparing A with B |
| test_resampling.csv | Central 95% ranges across 10,000 paired image resamples for B minus F and its change across objectives |

Interaction always subtracts CE from Fast-DRO for the same contrast and seed. An image resample uses identical indices across all paired fits within a group. It holds models and seeds fixed. The seed intervals condition on the observed test set. The two analyses address different sources of uncertainty.

The original training data, the OT references and the selection splits are outside this numerical reproduction package. No new model is fit by either script.
