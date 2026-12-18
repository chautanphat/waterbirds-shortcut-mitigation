# Post hoc checks

The original analysis in analysis/ retains the historical allocations. To reconstruct Table 6, filter nico_test_overlap.csv to WGA, then read B-F under CE, FastDRO and interaction followed by A-B under CE and FastDRO. Rows correspond to original, no_cross and unique_test_no_cross. The unit is a percentage point. The paired intervals use five seeds. The per-fit table provides the corresponding group minima.

The 25 records in nico_cross_split.csv identify exact duplicates across splits on the available source copy. The two reference-pool matches have role A and are unused. Checkpoint tie counts are in runs.csv. The numerical CSVs describe CPU reconstructions only. score_replay.json records the Spawrious diagnostic. nico_numerical.json records the separate NICO++ reconstruction.

These are derived evidence tables. Original images, model checkpoints and the upstream GPU feature cache are not distributed. The archived correctness tensors alone cannot reproduce image hashing, select other checkpoints or re-extract features.
