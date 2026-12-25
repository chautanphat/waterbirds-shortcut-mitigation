# Background Shortcut Learning Mitigation for Waterbirds: Week 6 Progress Report (From One Background to Many Birds)

Nguyen Dinh Minh Huy. LaTeX source: `main.tex` (same content, Springer LNCS template as Weeks 1, 2, 4 and 5); PDF: `main.pdf`.

> **Correction (25 December 2026).** Week 7 withdraws the hole-size result of this report. The gain of a smaller hole on corrected test labels (+2.04 points) does not appear on validation (−0.05 [−1.29, 1.20], nine detectors). Please read claim (1) of the abstract, row P1 of Table 1, Sect. 2 and Sect. 5 with this in mind. The rest of the text is unchanged.

**Abstract.** This report covers 28 November to 18 December 2026. It closes the two main open questions of Week 5 and presents a new line of work. (1) The smaller inpainted hole in AutoBackSwap (ABS) helps on corrected labels: +2.04 points of worst-group accuracy over ten paired detectors, positive in all ten. On the official labels there is still no gain (−0.33). (2) On UrbanCars, the collapse of ERM and the robustness of binary ABS replicate on three seeds (−71.7±2.4 against −0.2±0.7 points), so three-way ABS stays dropped. (3) In scenes with several birds, a classifier told which bird to label often answers for the majority. A ResNet-50 falls from 100% to 17% accuracy when four neighbors switch class. The error follows the minority bird, grows with the training correlation in two seeds, and is nearly additive in the neighbors. A vision transformer fails less but is less additive; a new check shows that a bounded output scale accounts for 58% of that apparent interaction. (4) A paper draft on this topic is ready for the team to read. All multi-bird results use development images, and the architecture comparison has one training seed.

## 1. Where Week 5 stopped

Terms follow the Week 5 report: **ABS**, **loose threshold** and **hole**, **WGA** (worst-group accuracy), and the three label views **official**, **corrected** (90 mislabelled test images relabelled) and **clean** (those 90 dropped). Table 1 lists the experiments proposed there.

*Table 1. Status of the Week 5 proposals.*

| ID | Question | Status |
|---|---|---|
| P1 | Is the loose-threshold effect real? | **Done**, as 10 detectors × 2 thresholds instead of 5 × 4. The Week 5 rule is met (Sect. 2). |
| P2 | Does the bank leak the label? | Not run as a probe. Code check: the pasted background is drawn from a random class, so bird remnants in the bank are not a direct label leak. |
| P3 | Do seams carry the label? | Not done. |
| P4 | UrbanCars on more seeds | **Done**, rule met (Sect. 2). |
| P5 | ABS when the second shortcut touches the foreground | Not done. Replaced by the multi-bird study, where the second cue is another bird. |
| P6 | ABS features with DPE | Not done. |

## 2. ABS: two questions closed

![](figures/week06_waterbirds_urbancars.png)

*Figure 1. (a) Change in WGA when the loose threshold goes from 0.9 (ABS default) to 0.6, one point per detector seed and label view. (b) UrbanCars accuracy change when background and co-occurring object both disagree with the label, relative to in-distribution accuracy; each point is one training seed.*

**Hole size (P1).** Each detector seed produces two banks, one per threshold, and one classifier per bank with the same seed. The test (corrected WGA, exact sign-flip over all blocks) was written down before the new runs. Seeds 0 and 3 are the earlier pairs. Seeds 1 and 2 are absent because in Week 5 they shared the detector of seed 0, so they are not independent detector pairs. Table 2 gives the result. The rule of P1 asked for at least +1 on corrected labels, no worse than −1 on official labels, and the same sign in most detectors; all three hold.

*Table 2. Loose 0.6 minus loose 0.9 over ten paired detectors, in percentage points. Intervals are 95% t intervals over detectors; p is the exact two-sided sign-flip test, whose smallest possible value here is .002.*

| Outcome | Mean | 95% interval | Positive | p |
|---|---|---|---|---|
| Corrected WGA (primary) | +2.04 | [1.40, 2.67] | 10 of 10 | .002 |
| Clean WGA | +1.80 | [1.16, 2.44] | 10 of 10 | .002 |
| Corrected average accuracy | +0.92 | [0.66, 1.18] | 10 of 10 | .002 |
| Official WGA | −0.33 | [−1.29, 0.63] | 3 of 10 | .449 |

The test images were already used during development in Week 5, so this is a replication over detectors and not a fresh test. A related idea did not work: choosing the hole per image from the detector’s score mass removed about 0.8 points more background than the fixed 0.6 threshold at matched bird residual, on both detectors tried. It failed its pre-set geometry gate and no classifier was trained.

**UrbanCars (P4).** With the recipe of Week 5, the BG+CoObj gap of ERM is −74.1, −71.6 and −69.4 for seeds 0–2, and that of binary ABS is −1.0, +0.2 and +0.2. In-distribution accuracy is the same (97.4 and 97.3). The other two checkpoint rules give the same picture. An audit also corrected our records: of 15 missing car masks, 9 were recovered and 6 source images were excluded, and the value logged as worst-group accuracy is the minimum of four pooled groups, not of the eight compositions. No reported gap changes.

## 3. New question: can a point query isolate one bird?

Waterbirds has one bird and a misleading background. We now place several birds in one scene and tell the model which one to label through a fourth input channel with a small Gaussian at the bird’s center. Any bird can be queried, so the same bird is the right answer for one query and a distraction for another.

**Training.** Composites of a target, a second bird and a habitat. The habitat agrees with the target’s class with probability p=.8, and the second bird with probability q: at q=.5 it is uninformative, at q=.7 it is predictive. **ERM** sees the originals, **U** also swaps backgrounds, and **R** also redraws the second bird. The three mislabelled species count as landbirds throughout.

### 3.1 Two birds

A first pilot without a query (10 fits) separated no method: accuracy under conflict was 93.4–96.1% for all of them, and a fixed crop did as well, because the target was always on the left. With a point query the methods differ. **PairAcc** is the share of scenes in which both birds are labelled correctly. Table 3 shows how much more R gains over U when the neighbor is predictive.

*Table 3. Interaction (R − U at q=.7) − (R − U at q=.5), in points of PairAcc, and the matching interaction in calibrated distractor loss. Four sets of fits, 95% family intervals.*

| Data block | Seed | PairAcc | Calibrated loss |
|---|---|---|---|
| 1103 | 1103 | +5.1 [1.7, 8.2] | +.056 [.038, .075] |
| 1103 | 4409 | +1.9 [−1.8, 5.2] | +.058 [.032, .088] |
| 5501 | 5501 | +5.2 [2.1, 8.6] | +.084 [.057, .116] |
| 6619 | 6619 | +9.6 [5.2, 14.1] | +.086 [.061, .113] |

The loss version holds in all four sets. The accuracy version is not clear in one of them, which shows that training seed matters about as much as the interval width. With two birds of opposite class the errors almost exclude each other: ERM gets both wrong in 0.1% of scenes. A failing model gives both birds the same label.

**Checks on the first pilot (no query).** Three smaller studies used the ten pilot fits.

- *Size.* On 120 layouts with the second bird at 0.1 to 2 times the target’s area, the cost of a conflicting bird rises with its size in every fit. For ERM at q=.7 the added loss goes from .003 to .273. The extra cost of training at q=.7 instead of .5 is larger for U than for R, but clearly so only at twice the target’s area (+.086 [.012, .169]).
- *Last layer.* Retraining only the last layer on balanced data reduces background reliance (ERM at q=.7: .124 to .073 in calibrated loss), but leaves the extra reliance on the second bird that comes from training at q=.7 instead of .5 (+.033 before and +.033 [.016, .054] after). For R this extra reliance is not distinguishable from zero. An earlier note called the dependence “feature-located”; we withdrew that as a causal claim.
- *Image audit by a vision-language model.* It names the target as the dominant bird in 84%, 45% and 7% of scenes when the second bird has 0.5, 1 and 2 times its area. Its realism score is useless: every image, real photos included, got 5 of 5. People still have to judge realism. 114 of 1,584 items were not reached.

### 3.2 Five birds

We fix the target and let each of four neighbors take either class, which gives 16 scenes per layout, in 94 layouts with two backgrounds and two mirror images.

![](figures/scene-2.jpg) ![](figures/scene-3.jpg) ![](figures/scene-4.jpg) ![](figures/scene-5.jpg) ![](figures/scene-6.jpg)

*Figure 2. The yellow landbird at center left is the target throughout. One more neighbor becomes a waterbird in each panel. Green boxes are correct answers of the ERM ResNet and orange boxes are errors. In the last panel the target is called a waterbird.*

![](figures/two_seed.png)

*Figure 3. Accuracy on the target by number of opposite-class neighbors, ResNet-50. Filled markers: seed 1103; open markers: seed 4409.*

**F1. The training correlation amplifies the failure, in both seeds** (Fig. 3). At q=.7 and four conflicts, ERM is correct in 17.3% and 25.5% of views, U in 35.6% and 38.8%, and R in 74.5% and 75.0%. Going from q=.5 to .7 increases the loss between zero and four conflicts by 36 and 29 points for ERM, 48 and 40 for U, and 11 and 8 for R. A loss of about 46 points remains for ERM at q=.5, so the correlation is not the only cause.

**F2. The error follows the minority.** The only bird of its class is misread about equally often whether it is the target (17%) or a neighbor (16%). Moving four donor birds through four positions leaves the accuracy at 12–15% for every position and every donor.

**F3. Occupied area matters more than count.** At equal total area, three small neighbors cost ERM 5.7 and 6.6 points less than two larger ones (two seeds). Distance has a small effect, and in the reverse direction: near birds hurt slightly less.

**F4. Effects are nearly additive in the ResNet.** Interactions between neighbors carry 0.19% of the margin variance within a view. From five of the 16 scenes we predict the other eleven with a mean error of 0.44 logits.

**F5. The slope grows with q.** Over five values of q from .5 to .9, the margin change per unit of signed count (same-class minus opposite-class neighbors) rises from 1.66 to 3.87 for ERM and from 1.07 to 1.70 for R (one seed). Two qualifications apply. After temperature scaling the ERM slope stops rising at q=.8 (1.07, then .97). And whether the habitat is predictive hardly changes the effect of q for ERM (difference .02 [−.09, .11] between p=.8 and p=.5), while it does for U (.18 [.08, .28]) and R (.17 [.09, .25]).

## 4. This week: architectures, saturation and the draft

Nine new fits compare a ViT-S/16, a ResNet read only around the query, and a ResNet with a nonlinear head (4 h 23 min on two T4 GPUs). Table 4 summarizes them.

*Table 4. ERM models at q=.7, seed 1103. Interaction is the share of within-view margin variance that an additive rule cannot explain, before and after allowing one bounded output curve per network.*

| Model | Bird alone, accuracy (%) | Four conflicts, accuracy (%) | Interaction, raw (%) | Interaction, after curve (%) |
|---|---|---|---|---|
| ResNet, global pooling | 94.2 | 17.3 | 0.19 | 0.19 |
| ResNet, pooling at the query | 96.3 | 90.7 | 0.25 | 0.25 |
| ResNet, nonlinear head | 95.2 | 15.7 | 0.46 | 0.22 |
| ViT, class token | 89.6 | 70.0 | 5.26 | 2.21 |
| ViT, patch mean | 90.4 | 67.8 | 5.02 | 1.66 |

**The ViT is not simply “less additive”.** Its margins level off near −17 and +19 logits. If neighbors add up in an internal score and the output is bounded, the margin shows interactions that the neighbors do not have. We fitted one bounded curve per network to test this (Fig. 4). For the class token it explains 58% [50, 65] of the interaction. What remains is still about twelve times the ResNet’s value. Two controls behave as they should: a purely saturated table is explained almost completely (2.28% to 0.16%), and interactions moved to other scenes are not explained at all. This revises the note in our architecture summary that the ViT’s residual is compounding and not saturation: it is partly saturation.

![](figures/saturation.png)

*Figure 4. Margin variance left unexplained by an additive rule, and by an additive rule followed by one bounded curve per network. Bars are 95% family intervals. The curve is chosen on the same data, so this is the most it can explain.*

**Where the interaction arises (first layer-wise result).** We applied the same additive test to the intermediate features of nine trained models and three earlier ResNets, on 20 layouts. Table 5 gives the share of the feature change that the sum of single changes misses. In the ResNet, neighbors do interact in the last feature map (3.2%), but averaging over positions removes most of it (1.0%) and the linear head removes more (0.2%). A nonlinear head brings some back (1.3%). In the ViT the share grows inside the network, mostly after block 6, and is already 13% in the class token before the readout. The ViT’s interaction is therefore not created only by the bounded output. U and R end lower in the last block (7.5% and 8.3%). These numbers describe features; they do not show which layer causes an error. That is the job of the patching runs (W5 in Table 6).

*Table 5. Share (%) of the change from the all-aligned scene that an additive rule misses, by depth. ERM models at q=.7, seed 1103. The share is relative to the aligned scene, so it is not on the scale of Table 4. The raw files hold totals only, so no intervals are given.*

| ResNet | Stage 2 | Stage 3 | Stage 4 | Pooled | Margin |
|---|---|---|---|---|---|
| Global pooling | 0.04 | 1.46 | 3.18 | 0.97 | 0.22 |
| Pooling at the query | 0.04 | 1.17 | 3.26 | 2.10 | 0.31 |
| Nonlinear head | 0.04 | 1.45 | 3.05 | 0.89 | 1.26 |

| ViT | Block 3 | Block 6 | Block 9 | Block 12 | Pooled | Margin |
|---|---|---|---|---|---|---|
| Class token | 1.42 | 2.26 | 10.18 | 13.23 | 19.58 | 12.27 |
| Patch mean | 0.35 | 1.60 | 3.83 | 11.33 | 14.41 | 10.85 |

**Most of the target’s evidence survives in the ResNet.** Changing only the pooling weights of the frozen network to a small window around the query raises four-conflict accuracy from 17.6% to 91.5%. A 128-pixel crop reaches 95%, so this is a diagnostic and not a better method.

**Better use of nine scenes.** To predict the hardest scene (four conflicts), measuring the four scenes with three changes is better than the four with one change: the error falls from 0.98 to 0.32 logits for the ResNet and from 3.21 to 1.14 for the ViT. Combining both sets is exact if neighbors interact only in pairs, and gives 0.04 and 0.70. It brings no clear gain for the nonlinear head.

### 4.1 Paper draft

The draft *When the Flock Overrides the Point* merges three short drafts and is now in the LNCS template, without a target venue. It is in `docs/flock/draft/` of the workspace repository. Changes since the first version:

- related work on logit additivity, interaction orders, pooling and paired sampling was added;
- pooling is presented as a diagnostic, and the title no longer promises to reduce interference;
- the second ResNet seed, the saturation check, the layer-wise shares and the nine-scene design were added;
- the error ratio of the nonlinear head (.246), which does not fit the one-third rule, was missing from the text and is now reported;
- the handling of the three mislabelled species is stated.

**Number check.** Re-running the three analysis scripts on the stored predictions reproduced every stored value exactly (39 prediction files, 12 models in the design table, 11 in the audit). All entries of the two tables taken from repository summaries match their CSV files. One range was wrong in the draft and in our architecture summary: pair accuracy of the 16 fits is .50–.90, and .05–.19 with a shuffled query (not .50–.89 and .05–.18). Both are corrected.

## 5. For the team to decide

**Overlap with the label-error draft.** The hole-size result was also written up as a separate note, with the claim that label errors hide a robustness gain. That is the main claim of the team draft in `report/ACIIDS_2027`, for other methods. The label error itself is not new: the Waterbirds repository and MaskTune (arXiv 2210.00055) report it. I suggest not publishing a separate note. The ten-detector result could instead serve as a second, independent example in the team draft, if the authors agree.

## 6. Next steps

*Table 6. Proposed order. W codes match the team slides and the draft’s last appendix. Costs are estimates from this week’s timings: about 68 minutes of a two-GPU session for two fits.*

| ID | Work | Cost and state |
|---|---|---|
| W3 | Third ResNet seed; ViT on three seeds at both q | 3 waves of two fits, about 3.6 h with setup. ResNet: 2 of 3 seeds done. |
| W6 | Move the readout point and the input point separately | Inference only. Decides whether pooling at the query is useful with imprecise points. |
| W5 | Replace bird regions layer by layer | Additivity by layer is done (Table 5). Three CPU jobs that replace regions were launched on 18 December; their output is not in the repository yet. |
| W1 | Real photos with mixed flocks, labelled by two people | Annotation work, little compute. |
| W7 | q=.3 at p=.5 | Up to 5 waves. Direct test of the role of training correlation. |
| W2, W4 | Second renderer; three to six neighbors | After the items above. |

The weekly GPU quota is expected to reset on 19 December at 07:00 (Vietnam time). No new run will start without approval.

## 7. Limits

- All multi-bird results come from composites, one renderer and development images. The final test bank is unopened.
- Intervals in the multi-bird sections resample scenes with the trained weights fixed. They do not include variation between training runs. Two-seed evidence exists only for the ResNet effect of q and for the two-bird study.
- ResNet and ViT differ in optimizer and pretraining, so the comparison does not isolate attention.
- The layer-wise shares cover 20 layouts and one seed, without intervals, and are descriptive.
- The pilot checks in Sect. 3.1 use one seed and models without a query.
- The saturation and nine-scene analyses were designed after seeing the data and need confirmation on new layouts.
- The Waterbirds test set was used in development, and the gain appears only on corrected and clean labels.
