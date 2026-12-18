# P4A + P4B · Interim NICO++ analysis · 15 December 2026

The author requested NICO++ results after parts 1–3 arrived. The original plan called for scoring after combining all four parts. We scored the 45 locked NICO++ runs before Waterbirds Part 4. Keep this timing deviation in the research record. Part 4 covers a different dataset and is absent here. No change to seeds, selection, or planned outcomes. No P4C conclusion.

## Reproduce

Use Python 3, NumPy, SciPy and pandas with assertions enabled. The original three ZIPs are not duplicated here. See P4AB_joint/sources.csv for checksums. Place only the three original result archives in a directory named inputs. From the extracted folder run

    python merge_nico.py protocol inputs .
    python sensitivity.py P4AB_joint protocol

The first step needs original ZIPs. You can run the second step directly on the predictions supplied here. With matplotlib use python summary.py P4AB_joint P4AB_NICO_Results_VI.pdf to render the one-page note. The note includes interpretation specific to this cohort and is not a template for other runs.

## Reading the outputs

P4AB_joint/metrics.csv contains per-fit WGA, Worst4, average accuracy and loss coefficients. The primary test contains 1792 rows. Unique keeps 1788 after removing exact repeats. Selected uses validation only. e100 is the last epoch. The paired_sensitivity table reports t intervals over five seeds and separate fixed-model percentile ranges from 10000 shared within-group test image resamples. Seed numbers in each contrast row contain the paired differences. Comparisons between P4B and P4A change classifier and optimizer together. Never pool repeats with earlier experimental cohorts.

P4A CE selected R then D are the planned ordered tests. Other comparisons are descriptive. In turnover.csv ties use the lowest group ID. The group counts in named_group_means.csv include ties. Q5 metrics are cumulative through each checkpoint excluding skipped updates. The two-stage training and scoring code in protocol/ is the original four-part release. The separate merge_nico.py retains the validation checks and changes the input scope to the first three parts.
