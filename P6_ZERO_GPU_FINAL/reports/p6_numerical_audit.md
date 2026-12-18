# Numerical audit of P5A and P6

The flagged minus signs and table alignments were checked against the rendered P5A pages and underlying values. All seven targets passed. The table references in this list use P5A numbering.

| Target | Verified value in percentage points or accuracy percent |
|---|---|
| Waterbirds CE .70 | R 6.23, G 4.12 |
| Waterbirds CE .43 | B 61.18, F 51.14 |
| NICO++ CE fresh shuffles | G −2.19 |
| Earlier NICO++ CE A minus Pos | −6.80 |
| S5 Waterbirds G change | Archived image interval [−7.09, −5.03] |
| S7 filtered exploratory CE G | −4.42 |
| S9 alternative order | All 30 R, G and D entries matched the five paired rows per loss |

One additional rounding correction concerns the upper confidence endpoint of R for the four new shuffles. The unrounded endpoint is 17.164774, which rounds directly to 17.16. This replaces 17.17 for this comparison only. The historical intermediate-order figure shows both losses and is now captioned accordingly in S16.

For each seed, compute R = B − F, G = A − B, D = R − G, and A − F = R + G on unrounded WGA values. Averages of B are over fit scores after computing each fit's minimum. Paired intervals use the Student t quantile with four degrees of freedom. Rounded columns need not subtract exactly. The audit JSON records all selected and final-epoch settings, three shuffle schemes, the cited earlier values and class checks. Rows for a setting and effect contain the mean, lower and upper limits in order.

With five shuffles in NICO++ ResNet CE, G is −2.19 [−9.01, 4.63]. Its sign remains unresolved. D is 15.15 [6.17, 24.12]. Five agreeing signs would give a two-sided fair-sign probability of 0.0625. The additional paired seed and image bootstrap gives R [5.06, 19.37], G [−13.60, 6.69], D [2.69, 27.99] and A − F [−3.40, 20.61]. These ranges are exploratory, conditional on observed assignments. The bootstrap target uses unique photos. The primary target uses the full filtered record set. Five seed blocks limit precision.

The original exploratory study, overlap-filtered recomputation, later planned contrasts, P5A assignment sensitivity and retrospective P6 diagnostics have distinct roles. No new seed, dataset or trained endpoint was added by this revision.
