# Background Shortcut Learning Mitigation for Waterbirds: Week 7 Progress Report (What Makes AutoBackSwap Work, and a Correction)

Nguyen Dinh Minh Huy. LaTeX source: `main.tex` (same content, Springer LNCS template as the earlier weeks); PDF: `main.pdf`.

**Abstract.** This report covers 19 to 25 December 2026 and returns to the original Waterbirds benchmark. (1) A correction: Week 6 reported that a smaller inpainted hole improves AutoBackSwap (ABS). The gain appears on test but not on validation, so we no longer claim it. (2) Swapping backgrounds does most of the work. Pasting birds onto clean photos, without inpainting, scores 92.41 against 92.33 for ABS, and we detect no difference. (3) Telling the model where the bird is gives no established gain on one-bird images. (4) ABS reacts to scenery cut out together with the bird; whether this costs accuracy is open. (5) Models trained on two-bird scenes transfer to one-bird photos better than ordinary training. A distillation experiment is scheduled for 26 December and has no result yet.

## 1. Terms, and where Week 6 stopped

**Metric.** The classifier separates landbirds from waterbirds. **WGA** is the accuracy on the worst of the four groups of bird type and background. *No minority* means that training sees only landbirds on land and waterbirds on water. Official test WGA is the primary number unless stated otherwise.

**Labels.** Three landbird species are labelled as waterbirds in the dataset. **Official** scores use the labels as shipped. **Corrected** scores relabel these species, which changes 90 test images and 18 validation images.

**Methods.** **ERM** is ordinary training. **ABS** finds the bird with a small *detector* network, fills the hole it leaves by inpainting, and pastes the bird onto another inpainted background. The *loose threshold* of the detector sets the size of the hole; a lower value gives a smaller hole. Two variants are new here. They use the ground-truth bird mask and clean Places photos from the training rows, without inpainting. **Swap-100** pastes every bird onto a random background. **Swap-50** does this for half of the views and keeps the original image for the other half. Figure 2 shows examples. The workspace calls them U-AugOnly and U.

**Statistics.** Values are means over three seeds, and ± is the standard deviation. Brackets are 95% t intervals over trained models: seeds, detectors or fits, never images. With three seeds they are wide and descriptive.

*Table 1. Status of the Week 6 next steps.*

| ID | Work | Status |
|---|---|---|
| W5 | Replace bird regions layer by layer | **Done** for the ResNet, one seed (Sect. 6). |
| W3 | Third ResNet seed, more ViT seeds | Not done. Priority moved back to Waterbirds. |
| W6 | Move the readout and input points separately | Not done. |
| W1 | Real photos with mixed flocks | Not done. |
| Others | More correlations, renderer, neighbors | Not done. |

One item from Week 5 is also closed. ABS with minority images now has three seeds: 93.32 ± 0.96, against 78.45 ± 2.22 for ERM. The paper reports 93.0 ± 0.9 for ABS.

## 2. Correction: the smaller hole does not hold on validation

**We withdraw the Week 6 claim that a smaller hole improves worst-group accuracy.** Week 6 found that lowering the loose threshold from 0.9 to 0.6 raises corrected test WGA in ten of ten detectors, and called the question closed. But the threshold had been chosen after looking at test results. We therefore scored the same models on validation, without new training (Table 2, Figure 1).

*Table 2. Loose 0.6 minus loose 0.9, paired by detector, in points; accuracy is the average over all images. One detector has no saved validation predictions, so the middle column repeats the test result for the nine detectors that do.*

| Outcome | Test, 10 detectors | Test, same 9 | Validation, 9 |
|---|---|---|---|
| Corrected WGA | +2.04 [1.40, 2.67] | +1.96 [1.27, 2.66] | −0.05 [−1.29, 1.20] |
| Official WGA | −0.33 [−1.29, 0.63] | −0.20 [−1.23, 0.84] | −0.57 [−1.56, 0.42] |
| Corrected accuracy | +0.92 [0.66, 1.18] | +0.88 [0.60, 1.15] | +0.39 [0.10, 0.68] |

The missing detector does not explain the gap. The validation interval still allows a small gain of up to about one point, so this is a failure to confirm and not proof of no effect. Validation also has limits: it selected the checkpoints, and its waterbird-on-land group has only 133 images. Only a small gain in average accuracy appears on both splits. A clean answer needs data that was not used in development.

**For the ACIIDS draft.** Week 6 suggested this result as a second example that label errors hide a robustness gain. I withdraw that suggestion.

![](figures/hole.png)

*Figure 1. Effect of the smaller hole on test (circles, ten detectors) and on validation (squares, nine detectors), with 95% intervals.*

## 3. What makes ABS work: the background swap

![](figures/inputs.jpg)

*Figure 2. One training bird as each method sees it. Swap-50 uses the first and third images in equal parts. Illustration rebuilt for this report: the ABS cut-out is approximated from the true mask on the 16×16 grid, the clean background is another Places photo, and random scaling, rotation and shifts are left out.*

*Table 3. Test WGA (%) of ABS and the two swap variants, three seeds.*

| Method | Official, no minority | Corrected, no minority | Official, with minority | Corrected, with minority |
|---|---|---|---|---|
| ERM | 33.38 ± 1.51 | 33.19 ± 1.52 | 78.45 ± 2.22 | 81.41 ± 2.51 |
| ABS | 92.33 ± 0.16 | 91.69 ± 0.22 | 93.32 ± 0.96 | 93.83 ± 0.41 |
| Swap-50 | 85.66 ± 2.34 | 84.65 ± 2.39 | 91.28 ± 0.41 | 94.11 ± 0.56 |
| Swap-100 | 92.41 ± 1.04 | 93.73 ± 2.48 | 93.87 ± 0.95 | 94.72 ± 0.24 |

**Inpainting is not needed to reach this score.** Without minority images, we detect no difference between Swap-100 and ABS: +0.09 [−2.78, 2.96] official and +2.04 [−4.26, 8.34] corrected. These intervals are too wide to call the methods equal. The comparison also does not isolate inpainting, because mask, background and batch schedule all change. Swap-100 needs a mask for all 4,555 training images, while the ABS detector learns from 200.

**Original images hurt when minority images are absent.** Swap-50 is below Swap-100 in all three seeds, by 6.75 points on average. A possible reason, not tested, is that the original half still pairs bird and background perfectly. With minority images the gap shrinks to 2.60 points, and to 0.61 on corrected labels.

**The first half of swapped views brings almost all of the gain.** Figure 3b varies the share in one fixed pipeline (zero channel, Sect. 4). Going from 0% to 50% adds 66.40 points [59.13, 73.68]. Going from 50% to 100% adds 3.53 [−0.75, 7.81], positive in all three seeds.

![](figures/swap.png)

*Figure 3. Official test WGA of each seed without minority images. (a) The methods of Table 3 and ERM on a bird crop. (b) Share of swapped views, with an extra input channel that is always zero or holds the true mask; lines join the means.*

**Official WGA has little room left in this setting.** Without minority images, a classifier that is perfect on corrected labels would score about 92.7 official WGA, because it disagrees with the wrong test labels. Models can score higher, as the runs with minority images do, partly by learning the same label error. We therefore do not use “higher than 92.4” as a goal, and we report corrected scores alongside.

## 4. Does knowing where the bird is help?

**Cropping to the bird helps, but far less than swapping.** ERM trained and tested on a window around the true bird rises from 33.38 to 46.00 (+12.62 [7.62, 17.62]). The window still shows about 43% of the background.

**ERM has learned usable bird features, but the background overrides them.** On 532 validation images, we covered the whole background of trained ERM models with a flat color. Their worst group rose from 37.6 to 87.2 without retraining. This check was added after earlier results, uses the true mask, and has 133 images per group.

**A location channel gives no established gain.** We added a fourth input channel that marks the bird, either as a Gaussian spot or as its true mask. The six models given the spot ignored it. Table 4 compares the mask with a channel that is always zero.

*Table 4. Official test WGA (%) by share of swapped views, no minority. The last column is the paired difference.*

| Swapped views | Mask channel | Zero channel | Mask minus zero |
|---|---|---|---|
| 0% | 21.63 | 22.07 | −0.44 [−16.37, 15.48] |
| 50% | 91.12 | 88.47 | +2.65 [−3.54, 8.84] |
| 100% | 92.47 | 92.00 | +0.47 [−4.10, 5.03] |

At 50% the mask helps in all three seeds, but the interval includes zero. The planned test, whether the benefit changes from 0% to 100%, is inconclusive (+0.91 [−15.51, 17.33]). Models trained on swapped views do use the mask: giving them the mask of another image costs 2.18 points on average at both 50% and 100%, and almost nothing at 0%. Using a cue is not the same as gaining from it.

**Why 0% is lower than ERM in Table 3.** The 0% arm (22.07) sees the same kind of images as ERM (33.38), but it uses the ABS training recipe, with a lower learning rate (0.001 against 0.003) and weaker weight decay, and two views per image. The two rows are different recipes and should not be compared.

**The choice of checkpoint changes the numbers, not the direction.** Validation without minority images cannot see background reliance. At the last epoch instead of the selected one, ERM on the crop moves from 46.00 to 59.67, while the zero-channel arms at 50% and 100% move by less than one point. For new experiments the checkpoint rule should be fixed in advance.

## 5. Which cue does ABS still use?

We compared trained models on 1,064 controlled validation composites: 532 birds, each on a land and on a water background. The rules were written before the runs. Effects are changes in the *logit margin*, the difference between the scores of the two classes before they become probabilities.

*Table 5. Effect of two possible cues on the logit margin. Intervals are over trained models (4 ABS, 3 Swap-100, 3 ERM).*

| Cue | ABS | Swap-100 | ERM | ABS − Swap-100 |
|---|---|---|---|---|
| Inpainted hole, all pairs | +0.066 | +0.049 | +0.098 | +0.017 [0.006, 0.028] |
| Inpainted hole, equal area | +0.021 | +0.031 | +0.040 | −0.010 [−0.041, 0.021] |
| Scenery, water minus land | +0.63 | +0.14 | +0.11 | +0.49 [0.46, 0.51] |

**We found no established ABS-specific use of the inpainted hole.** A simple probe can locate the inpainted region from the features of every network, including one never trained on Waterbirds. Being detectable does not mean being used. ABS reacts slightly more than Swap-100 over all pairs, but not over the 323 pairs where the hole and its control region have similar areas, which was our required check. ERM, which never saw inpainting, reacts most.

**ABS does use the scenery it carries along.** ABS cuts birds out on a 16×16 grid, so squares of the original scene come with them (Figure 4). They fill about 22% of the cut-out. Without minority images they always show the habitat that matches the label. Replacing land scraps by water scraps moves ABS toward “waterbird” far more than Swap-100.

![](figures/carried_scenery.jpg)

*Figure 4. The same bird on the same background with its own scenery scraps, scraps from land photos, scraps from water photos, and no scraps. Views are zoomed in on the bird.*

**Whether this costs accuracy is open.** On official labels ABS and Swap-100 score almost the same. On corrected labels Swap-100 is 2.04 points higher, with an interval that includes zero, so a cost is possible but not shown. The test also uses composites, and square scraps are a kind of image that Swap-100 never saw in training. We have not searched the literature for this cue, so we do not call it new.

## 6. From two birds back to one

**Two-bird models transfer to one-bird photos better than ERM.** Week 6 trained models on scenes with two birds and a *query*, an input channel that marks which bird to label. There, **ERM** sees the original scenes, **U** also swaps the background, and **R** also replaces the second bird. We applied these models without retraining to one-bird Waterbirds photos, with the true bird position as query. We first removed every image that shares a bird or background with their training data, since about 59% of their training backgrounds are Waterbirds photos. This leaves 2,392 of 5,794 test images.

*Table 6. Two-bird models on one-bird test photos, WGA (%), four fits each. The worst official group, waterbirds on land, has 264 images.*

| Model | Official | Corrected | Official, minus ERM |
|---|---|---|---|
| ERM | 71.1 | 76.7 | |
| U | 83.3 | 89.6 | +12.22 [4.86, 19.57] |
| R | 83.2 | 90.3 | +12.12 [4.17, 20.07] |

R minus ERM was the planned comparison. Two of the four fits share a data block, so the interval may be too narrow. We detect no difference between R and U (−0.09 [−2.98, 2.79]). One-bird photos contain no second bird, which is what R is designed to handle. ERM models that read only around the query reach a similar level (82.2 to 84.1, three fits), so background swapping is not the only route. These models use other data, corrected training labels and a true query, so Table 6 must not be ranked against Table 3.

**A neighbor’s influence stays local until the last stage (W5).** In the ResNet we restored the changed bird regions layer by layer. Up to stage 3, this removes 92 to 100% of the neighbors’ effect. At the last layer about half of the effect sits outside those regions, and the curve is the same for one to four neighbors. U and R mainly weaken the influence in that last stage. This is one architecture and one training seed, and in one of the tests two of the three jobs stopped early.

## 7. Next: can a teacher pass on robustness?

The question is whether a network that sees only original images can become robust by copying a Swap-100 teacher. If so, the student would need neither masks nor swapped images of its own.

*Table 7. Planned distillation runs. Each arm has three seeds.*

| Step | Runs | State |
|---|---|---|
| 1 | Student on original images: usual label loss against teacher outputs only (6 runs) | Prepared, scheduled for 26 December, about 3.5 h. **No result yet.** |
| 2 | The three remaining arms, including swapped images | Only if in step 1 the teacher arm is better in all three seeds. |
| 3 | Teachers trained on several birds | Not approved, design open. |

**Rule for step 1, fixed before any run.** The measure is the lower accuracy of the two groups whose background contradicts the label, on validation. The checkpoint is the first epoch with the best validation accuracy on the two matching groups; the last epoch is reported next to it. *Pass* means that all three seeds favor the teacher and the 95% interval is above zero. A mean at or below zero stops this direction. Anything else is inconclusive, and no seeds are added.

**What step 1 can and cannot show.** We expect an interval of about ±11 points, so only a large effect would pass. The gate to step 2 is weaker than a pass: a useless teacher would still win in all three seeds about one time in eight. The two arms also differ in more than the teacher. Both weight the classes in nearly the same way, but the label arm uses label smoothing of 0.1, the teacher arm does not, and the two losses differ in scale. A win would therefore not prove that the teacher’s knowledge of single images is the reason. A null result is plausible too: on original images the teacher differs from ERM 4 to 6 times less than on swapped ones.

## 8. Limits

- The Waterbirds test set has been used throughout development. Test numbers here are not a fresh evaluation.
- Most comparisons have three seeds, one architecture (ResNet-50) and one dataset. A second benchmark is needed before any general claim.
- The swap variants, the crop and the mask channel all use ground-truth masks.
- Prediction files, scoring scripts and the pre-written rules are in the workspace repository (`ndmhuy/AutoBackSwap-repro`, private).
