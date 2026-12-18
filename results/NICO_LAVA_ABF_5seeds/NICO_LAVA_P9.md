# LAVA on NICO++ B2

**Finding for P9.** Reversing the within-group assignment of LAVA-derived probabilities reduced worst-group accuracy relative to a shuffle in all five seeds. The original assignment beat the shuffle in three seeds. This exploratory comparison extends the diagnostic to a second scoring rule on the same split. It does not establish an optimal ranking or an effect across datasets.

## Results

ResNet-50, cross-entropy, 100 epochs, target ρ = 0.43, global ESS = 1,238.4. The experiment converts global LAVA scores into class-balanced sampling probabilities. A uses the original assignment, B one fixed shuffle per group per seed and F the reverse within each group. The three arms share group mass and the full probability multiset within each group. The checkpoint maximizes validation WGA, then validation accuracy, then favors the earliest epoch.

| Seed | A (%) | B (%) | F (%) | R = B − F | G = A − B | D = R − G | A − F |
|---|---:|---:|---:|---:|---:|---:|---:|
| 41001 | 48.00 | 50.00 | 46.00 | 4.00 | −2.00 | 6.00 | 2.00 |
| 41002 | 48.00 | 50.00 | 42.86 | 7.14 | −2.00 | 9.14 | 5.14 |
| 41003 | 50.00 | 48.00 | 40.82 | 7.18 | 2.00 | 5.18 | 9.18 |
| 41004 | 50.00 | 46.94 | 42.86 | 4.08 | 3.06 | 1.02 | 7.14 |
| 41005 | 52.00 | 46.94 | 40.82 | 6.12 | 5.06 | 1.06 | 11.18 |
| **Mean** | **49.60** | **48.38** | **42.67** | **5.71** | **1.22** | **4.48** | **6.93** |

All differences are percentage points computed before rounding. Each fit contributes its own minimum over 36 groups. The landways/water group was worst under F in four of five seeds. Its mean accuracy was 57.14% under A, 51.84% under B and 44.08% under F. A different group can determine the minimum in each arm.

## Uncertainty and sensitivity

| Effect | Paired t, 95% | Test photos only, 95% | Seeds and test photos, 95% |
|---|---:|---:|---:|
| R | [3.75, 7.67] | [0.00, 10.59] | [−0.80, 11.80] |
| G | [−2.68, 5.13] | [−6.00, 6.94] | [−6.80, 8.00] |
| D | [0.17, 8.79] | [−3.20, 12.17] | [−4.90, 14.52] |
| A − F | [2.51, 11.35] | [−3.14, 14.47] | [−3.60, 15.27] |

The paired t intervals condition on the 1,792 test records and use four degrees of freedom. Removing four duplicate records leaves every WGA unchanged. Both additional bootstrap analyses use 10,000 draws from the 1,788 distinct photos within groups, with shared indices across fits and minima recomputed per fit. The joint analysis also resamples five paired seed blocks. These exploratory percentile ranges capture sensitivity to the particular test photos. They do not account for the choice of split or method.

At epoch 100, R = 6.33 [0.81, 11.84], G = 1.20 [−0.16, 2.56] and D = 5.13 [−0.34, 10.60] using paired t intervals. The evidence for a positive D depends on checkpoint choice.

## Suggested paper text

On NICO++ B2, we also applied the assignment diagnostic to class-balanced resampling probabilities derived from LAVA scores. Across five ResNet-50 CE seeds, mean validation-selected test WGA was 49.60% for the original assignment, 48.38% for a within-group shuffle and 42.67% for reversal. Reversal cost 5.71 points relative to shuffling in the mean, while the original ranking gained 1.22 points. The cost exceeded the gain in every seed, although the joint seed and test-photo bootstrap interval for their difference included zero [−4.90, 14.52]. This exploratory result shows the same directional asymmetry under a second scoring rule on this allocation.

## Reproduction

The project's NICO_LAVA_Merge_CPU notebook supplied the merge code and verified input bundle. Both Desktop archives matched the attachment filenames and byte counts. All 15 job identities, histories, prediction IDs, probability hashes and selected epochs passed the merge checks. The training traces recorded 10 skipped mixed-precision updates across 64,500 batches, all at the last batch of epochs 94–98. All 15 histories reached epoch 100.

Run `python audit_lava.py` beside `NICO_LAVA_results.zip` with NumPy and pandas to recheck the archive, validation metrics and probability assignments and regenerate the two bootstrap tables. The merged ZIP includes raw predictions, histories, sampling traces, protocol and the five original result tables. Model checkpoints are separate. The additional bootstrap tables and audit script accompany the ZIP.
