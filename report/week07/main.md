# Background Shortcut Learning Mitigation for Waterbirds: Week 7 Progress Report (What Makes AutoBackSwap Work, and a Correction)

Nguyen Dinh Minh Huy. LaTeX source: `main.tex` (same content, Springer LNCS template as the earlier weeks); PDF: `main.pdf`.

**Abstract.** This report covers 19 to 25 December 2026. The work returned from multi-bird scenes to the original Waterbirds benchmark. (1) A correction: the gain from a smaller inpainted hole reported in Week 6 (+2.04 points of corrected worst-group accuracy on test) is absent on validation (−0.05 [−1.29, 1.20], nine detectors). We no longer claim it. (2) Swapping backgrounds does most of the work. Pasting birds onto clean photos, without any inpainting, matches AutoBackSwap (92.41 against 92.33 on three seeds). Keeping original images in half of the views costs 6.75 points, and cropping to the bird without swapping reaches only 46.00. (3) Telling the model where the bird is, through an extra input channel, gives no established gain on one-bird images. (4) AutoBackSwap reacts to the scraps of scenery cut out together with the bird, although we see no cost on real images. (5) A model trained on two-bird scenes transfers to one-bird photos better than ERM, but redrawing the second bird shows no added benefit there. A distillation experiment is scheduled for 26 December and has no result yet.

## 1. Terms, and where Week 6 stopped

Terms follow Weeks 5 and 6: **ABS** (AutoBackSwap), **ERM** (ordinary training), **WGA** (worst-group accuracy) and the label views **official** and **corrected** (90 mislabelled test images relabelled). Official test WGA is the primary number unless stated otherwise. *No minority* means that training sees only landbirds on land and waterbirds on water. Values are means over seeds 0–2, ± is the standard deviation, and brackets are 95% t intervals over seeds or detectors. With three seeds these are descriptive.

Two names are new. Both use the ground-truth bird mask and clean Places photos taken from the training rows, with no inpainting. **Swap-100** pastes every bird onto a random background. **Swap-50** does this for half of the views and keeps the original image for the other half. In the workspace they are called U-AugOnly and U. The third multi-bird method of Week 6, **R**, redraws the second bird, so it is undefined on one-bird Waterbirds images.

*Table 1. Status of the Week 6 next steps.*

| ID | Work | Status |
|---|---|---|
| W5 | Replace bird regions layer by layer | **Done** for the ResNet, one seed (Sect. 6). |
| W3 | Third ResNet seed, more ViT seeds | Not done. Priority moved back to Waterbirds. |
| W6 | Move the readout and input points separately | Not done. |
| W1 | Real photos with mixed flocks | Not done. |
| Others | More correlations, renderer, neighbors | Not done. |

One item from Week 5 is also closed. ABS with minority images now has three seeds: 93.32 ± 0.96 official WGA, against 78.45 ± 2.22 for ERM. The paper reports 93.0 ± 0.9.

## 2. Correction: the smaller hole does not hold on validation

Week 6 reported that lowering the loose threshold from 0.9 to 0.6 raises corrected test WGA in ten of ten detectors, and called the question closed. The threshold had been chosen after looking at test results, so we scored the same models on validation, without any new training. Table 2 and Figure 1a show the outcome.

*Table 2. Loose 0.6 minus loose 0.9, paired by detector, in points. One detector has no saved validation predictions.*

| Outcome | Test (10 detectors) | Validation (9 detectors) |
|---|---|---|
| Corrected WGA | +2.04 [1.40, 2.67] | −0.05 [−1.29, 1.20] |
| Official WGA | −0.33 [−1.29, 0.63] | −0.57 [−1.56, 0.42] |
| Corrected average accuracy | +0.92 [0.66, 1.18] | +0.39 [0.10, 0.68] |

Only a small gain in average accuracy appears on both splits. Validation has its own limits: it also selected the checkpoints, and its waterbird-on-land group has only 133 images. Still, the test result cannot be presented as evidence that a smaller hole improves worst-group accuracy. A clean answer needs data that was not used in development.

**For the ACIIDS draft.** Week 6 suggested this result as a second example that label errors hide a robustness gain. I withdraw that suggestion.

![](figures/overview.png)

*Figure 1. Panel (a): the Week 6 effect on test (circles) and on validation (squares), with 95% intervals over detectors. Panel (b): official test WGA of each seed when training has no minority images.*

## 3. What makes ABS work: the background swap

*Table 3. Test WGA (%) of ABS and the two swap variants, three seeds.*

| Method | Official, no minority | Corrected, no minority | Official, with minority | Corrected, with minority |
|---|---|---|---|---|
| ERM | 33.38 ± 1.51 | 33.19 ± 1.52 | 78.45 ± 2.22 | 81.41 ± 2.51 |
| ABS | 92.33 ± 0.16 | 91.69 ± 0.22 | 93.32 ± 0.96 | 93.83 ± 0.41 |
| Swap-50 | 85.66 ± 2.34 | 84.65 ± 2.39 | 91.28 ± 0.41 | 94.11 ± 0.56 |
| Swap-100 | 92.41 ± 1.04 | 93.73 ± 2.48 | 93.87 ± 0.95 | 94.72 ± 0.24 |

**Clean backgrounds match inpainted ones.** Swap-100 minus ABS is +0.09 ± 1.15 without minority images, and the sign changes across seeds. The two methods share the paste operation, optimizer and loss, but differ in mask, background and batch schedule. The comparison therefore shows that inpainting is not required for this result. It does not isolate the effect of inpainting. Swap-100 also needs a mask for all 4,555 training images, while the ABS detector learns from 200.

**Original images hurt when minority images are absent.** Swap-50 is below Swap-100 in all three seeds (−6.75 ± 2.53). A possible reason, not tested, is that the original half still pairs bird and background perfectly. With minority images the gap shrinks to −2.60 official and −0.61 corrected.

**The share of swapped views is the large effect.** We varied it in a separate pipeline whose fourth input channel is always zero, so optimizer and sampler stay fixed. WGA is 22.07 at 0%, 88.47 at 50% and 92.00 at 100%. The first step is worth +66.40 [59.13, 73.68]; the second is +3.53 [−0.75, 7.81], positive in all three seeds.

**Little headroom is left.** A classifier that is perfect on corrected labels would score only about 92.7 official WGA, because 90 test images carry the wrong label. This is not a strict limit, since training labels contain the same error, but “higher than 92.4” is a poor target.

## 4. Does knowing where the bird is help?

**Cropping to the bird.** We trained and tested ERM on a window around the ground-truth bird. WGA rises from 33.38 to 46.00 (+12.62 [7.62, 17.62]), still far below ABS. The window keeps about 43% of the background visible. In a later check on validation images, covering the whole background with a flat color raises the worst group of the trained ERM models from 37.6 to 87.2, without retraining. So ERM has learned usable bird features, and the visible background overrides them. That check uses the true mask and only 133 images per group.

**A location channel.** We added a fourth input channel that marks the bird, as a Gaussian spot or as its true mask. Models ignored the spot in all six runs. Table 4 compares the mask with the always-zero channel.

*Table 4. Official test WGA (%) by share of swapped views. The last column is the paired difference.*

| Swapped views | Mask channel | Zero channel | Mask minus zero |
|---|---|---|---|
| 0% | 21.63 | 22.07 | −0.44 [−16.37, 15.48] |
| 50% | 91.12 | 88.47 | +2.65 [−3.54, 8.84] |
| 100% | 92.47 | 92.00 | +0.47 [−4.10, 5.03] |

At 50% the mask helps in all three seeds, but the interval includes zero. The planned test, whether the benefit changes from 0% to 100%, is inconclusive (+0.91 [−15.51, 17.33]). Models trained on swapped views do rely on the mask more: shuffling it costs them more accuracy. Relying on a cue is not the same as gaining from it.

**Checkpoint choice matters.** Validation without minority images is saturated and cannot see background reliance. Scoring the last epoch instead of the selected one raises the arms trained without swapped views by 3 to 14 points in most cases and changes the swapped arms by about 2 or less. The direction of the swap and crop effects stays the same; the sizes do not. For new experiments the checkpoint rule should be fixed in advance.

## 5. Which cue does ABS still use?

We compared trained models on 1,064 controlled validation composites: 532 birds, each on a land and on a water background. The rules were written before the runs. Effects are changes in the logit margin.

**Inpainted holes: no ABS-specific reliance established.** A linear probe finds the inpainted region in every network, including one never trained on Waterbirds. Being detectable does not mean being used. ABS reacts to the hole slightly more than Swap-100 (+0.017 [0.006, 0.028]), but the difference fails our check on pairs of equal area (−0.010 [−0.041, 0.021]). In ABS training the visible hole area is also uncorrelated with the label (+0.001).

**Carried scenery: used by ABS.** ABS cuts birds out on a 16×16 grid, so squares of the original scene come along (Fig. 2). They fill about 22% of the cut-out and, without minority images, always show the habitat that matches the label. Replacing land scraps by water scraps moves the ABS margin toward “waterbird” by 0.63 [0.60, 0.66], and that of Swap-100 by 0.14 [0.12, 0.17]. The difference is +0.49 [0.46, 0.51].

![](figures/carried_scenery.jpg)

*Figure 2. The same bird pasted on the same background with, from left to right, its own scenery scraps, scraps from land photos, scraps from water photos, and no scraps.*

**What this does not show.** We see no cost on real test images, where ABS and Swap-100 score the same. The test uses composites, and square scraps are a kind of image that Swap-100 never saw in training. We have not searched the literature for this cue, so we do not call it new.

## 6. From two birds back to one

**Frozen transfer.** We applied the Week 6 two-bird models, without retraining, to one-bird Waterbirds photos. We first removed every image that shares a bird or background with their training data. This matters: about 59% of the backgrounds used to train them are Waterbirds photos. It leaves 2,392 of 5,794 test images. With the true bird position as query and four sets of fits, WGA is 71.1 for ERM, 83.3 for U and 83.2 for R.

- R minus ERM, the planned comparison, is +12.12 [4.17, 20.07]. Two of the four fits share a data block, so the interval may be too narrow.
- R minus U is −0.09 [−2.98, 2.79]. No difference was detected. One-bird images contain no second bird, which is what R is designed to handle.
- ERM models that read only around the query reach a similar level (82.2 to 84.1, three fits), so background swapping is not the only route.

These models use other data, corrected training labels and an oracle query, so the numbers must not be ranked against Table 3.

**Where a neighbor’s influence spreads (W5).** In the ResNet we restored the changed bird regions layer by layer. Up to stage 3, restoring those regions removes 92 to 100% of the neighbors’ effect. At the last layer about half of it (.52) sits outside them. The curve is the same for one to four neighbors. U and R do not change where the influence enters. They mainly weaken it in the last stage when the neighbor is not the queried bird. This covers one architecture and one training seed, and two of the three jobs stopped early in one of the tests.

## 7. Next: can a teacher pass on robustness?

The question is whether a network that sees only original images can become robust by copying a Swap-100 teacher. If so, a student would need neither masks nor swapped images of its own.

*Table 5. Planned distillation runs. Each arm has three seeds.*

| Step | Runs | State |
|---|---|---|
| 1 | Student on original images: hard labels against teacher outputs only (6 runs) | Prepared, scheduled for 26 December, about 3.5 h. **No result yet.** |
| 2 | The three remaining arms, including swapped images | Only if the teacher arm has the higher mean in step 1. |
| 3 | Teachers trained on several birds | Not approved, design open. |

The rule for step 1 was fixed before any run. The measure is the lower accuracy of the two groups whose background contradicts the label, on validation. *Pass* means that all three seeds favor the teacher and the 95% interval is above zero. A mean at or below zero stops this direction. Anything else is inconclusive, and no seeds are added. We expect an interval of about ±11 points, so only a large effect would show. A null result is plausible: on original images the teacher differs from ERM 4 to 6 times less than on swapped ones.

## 8. Limits

- The Waterbirds test set has been used throughout development. Test numbers here are not a fresh evaluation.
- Most comparisons have three seeds, one architecture (ResNet-50) and one dataset. A second benchmark is needed before any general claim.
- The swap variants, the crop and the mask channel all use ground-truth masks.
- The covering check in Sect. 4 was added after seeing earlier results.
- Prediction files, scoring scripts and the pre-written rules are in the workspace repository (`ndmhuy/AutoBackSwap-repro`, private).
