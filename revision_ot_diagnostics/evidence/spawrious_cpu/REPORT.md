# Spawrious M2M-Hard 8×

**CPU screening selects Global Matched. Keep the nine GPU fits unspent for the incremental-selection hypothesis on this allocation.** The three-diagnostic policy and the fixed Matched comparator select the same arm, so their paired test contrast would be zero by construction. The three trained arms could still support an external comparison of fixed samplers and a validation-resolution audit.

## Inventory and split verification

The official M2M archive contains 3,168 images in each of the 16 breed–context cells used here, for 50,688 images in the relevant inventory. The official M2M-Hard benchmark places the conflicting pairs outside its training allocation. The experiment uses a derived 16-cell allocation so conflicting groups have nonzero training support and the exposure diagnostic can be evaluated. The dataset definition and download are from the [Spawrious project](https://github.com/aengusl/spawrious). The train and test combinations are documented in the [official loader](https://github.com/aengusl/spawrious/blob/main/spawrious/torch.py).

| Split | Images | Allocation |
|---|---:|---|
| Train | 2,000 | Bulldog 125, dachshund 375, labrador 500, corgi 1,000. Twelve percent conflicting per class. |
| OT reference | 240 | Thirty per conflicting cell |
| Checkpoint validation | 160 | Ten per cell |
| Independent validation audit | 800 | Fifty per cell |
| Test | 1,600 | One hundred per cell |

The 4,800 selected paths are distinct. All 4,800 encoded SHA-256 hashes and all 4,800 decoded RGB hashes are unique. This confirms exact image disjointness. Asset-level source disjointness and near-duplicate absence remain unverified. The smallest conflicting training cell has seven images, and the largest demand from a single archive cell is 600. Each archive cell has enough images for the fixed allocation.

The frozen split and rule are in [the manifest](manifest.csv) and [the screening protocol](SCREENING_PROTOCOL.md). The [inventory](inventory.csv) records the actual demand and supply per cell. The [receipt](inventory_receipt.json) gives the source archive version and manifest hash.

## CPU sampler results

The CPU run extracted ImageNet V1 ResNet-50 features for the 2,240 train and OT reference images, calculated POTER potentials and generated the three probability vectors. They share a within-class cap of 20 and a class mass of 25% per breed. $E_{\max}=1,170.73$, or 58.54% of the training inventory.

| Sampler | $T$ | $E/E_{\max}$ | Lowest class ESS fraction | Conflict mass | Lowest conflict-cell enrichment | Worst conflict-cell occupancy relative to Nominal | Expected distinct images |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 3.9484 | 73.46% | 67.76% | 21.99% | 1.424× | 100.00% | 1,062.2 |
| Matched | 2.5345 | 43.00% | 35.17% | 30.01% | 1.646× | 99.53% | 1,000.8 |
| Transferred $T=1$ | 1.0000 | 7.10% | 5.39% | 64.21% | 1.059× | 77.40% | 624.8 |

Nominal and Matched pass both gates. Matched increases conflicting-group mass by 8.02 percentage points relative to Nominal and has the highest minimum conflicting-cell enrichment. The transferred temperature fails both gates. Its lowest conflict-cell occupancy is in bulldog/beach, where it retains 77.40% of Nominal's expected distinct-image coverage. Relaxing the two thresholds enough to admit all three would still select Matched by the enrichment criterion.

The low-resolution D3 branch uses the D1+D2 choice because selecting a checkpoint uses ten images per group. Validation-only sampler selection and validation ranking stability require predictions from trained models. The archived rule consequently predicts agreement with the fixed Matched policy and supplies no WGA advantage to test against that comparator on this allocation. The result establishes agreement at the decision stage. It leaves the accuracy ordering of the three samplers unresolved.

See the [timestamped decision](decision.json), [per-image probabilities and OT scores](sampling_probabilities.csv) and [cell-level diagnostics](group_diagnostics.csv). To repeat the run after preparing the selected images, use the local Python environment to run **revision_ot_diagnostics/run_spawrious_cpu.py** from the repository root.
