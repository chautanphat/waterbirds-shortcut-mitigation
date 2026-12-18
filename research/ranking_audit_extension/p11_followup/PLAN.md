# Waterbirds follow-up | 18 December 2026

Local plan, fixed before fitting K. The four completed Waterbirds A/B/F blocks and prior NICO++ results were known. This follow-up is exploratory. No external preregistration.

Use the archived P8-WB-original-config-v1 weights and original float32 features. Preserve all 4,795 training records, 599 conflicting reference records, 1,199 validation records (including references) and the disjoint 5,794 test records. Within each class and background, order records by ascending mean squared Euclidean distance to their five closest same-class conflicting references with stable ascending ID ties. Assign the final group weights in descending order. Use float64 distances on the frozen features. K is fixed across seeds. Verify exact per-group multisets, group masses, ESS, expected distinct records and TV. Do not change k or weights after viewing results.

Pair seeds 81001 through 81005 using the same ResNet-50 V1, FP32 CE, optimizer, 300 epochs, batch 128, data augmentation, sampling and checkpoint rules as P8. Select the earliest maximum validation WGA. Keep epoch 300 separate. Finish exactly five K fits, regardless of observed results. Use P8 A/B/F only when code signature, original weights, selection, validation and prediction checks pass. No use of test data for tuning.

Primary measure is test WGA(A) minus WGA(K), taking each minimum before pairing. Report five differences and their mean with a two-sided 95% paired Student t interval (df 4, approximately normal independent seed blocks conditional on the chosen data and recipe). Secondary contrasts are K minus B and A minus B. Also report epoch 300 and group accuracies. Report negative and inconclusive results. No equivalence claim or attribution of the published OT versus kNN gap.

NICO++ is a separate retrospective archive check. If probability lists, splits or checkpoints differ, do not subtract published effects. For the optional matched rerun, reassign the P4A probabilities by the archived five-neighbor distances, keep the P4A 100-epoch recipe, and compare to compatible archived P4A predictions on seeds 41001 through 41005. Record both test endpoints.
