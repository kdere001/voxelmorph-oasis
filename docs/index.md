---
layout: default
title: Unsupervised deformable registration of brain MRI
---

<!--
HOW TO USE THIS SKELETON
- Every "> **[write]**" block is a note for you: replace it with your own prose, then delete it.
  The notes list what the section should cover and the exact numbers; they are not text to keep.
- Tables, figures, equations and references are already in place. Edit them freely.
- Math: write $$ ... $$ both inline and on its own line (kramdown + MathJax). Single $ does not work.
- Figure files are in docs/figures/ (made by results.ipynb and diffeo_explainer.py).
- Length: 1,500-2,500 words is plenty.
-->

# Unsupervised deformable registration of brain MRI

Kaan Dere · [code](https://github.com/kdere001/voxelmorph-oasis) ·
[results notebook](https://github.com/kdere001/voxelmorph-oasis/blob/main/results.ipynb)

## Abstract

> **[write]** About 150 words, one paragraph:
> - Task: align two brain MRI scans of different people (inter-subject registration).
> - What you built: VoxelMorph from scratch in PyTorch, trained without labels (image
>   similarity + smoothness), plus the diffeomorphic variant (velocity field, scaling and squaring).
> - Data and protocol: Learn2Reg 2021 OASIS, 414 labelled subjects, scored on the 19 official
>   validation pairs at 1 mm.
> - Headline: Dice 0.572 → 0.720 (diffeo λ=0.1) with 0 folded voxels in all 19 pairs; the
>   plain network reaches the same Dice (0.721) only with 0.45 % folded voxels.
> - Comparison: matches a tuned classical method (diffeomorphic Demons, 0.719) with half the
>   per-pair spread; about 54 % of the gain of the published VoxelMorph-huge (0.847).
> - Second seed: retraining plain λ=0.03 and diffeo λ=0.1 with another seed confirms it.
>   Averaged over the two seeds both reach Dice 0.717; diffeo still has 0 folds (plain 0.49 %).
>   Seed-to-seed differences (0.007-0.009) are larger than the plain-diffeo difference (±0.001).

## 1. Introduction

> **[write]** 3-4 short paragraphs:
> - Why registration matters: comparing anatomy across people, atlases, longitudinal change,
>   and (your angle) radiotherapy, where contours are carried from one scan to another.
> - Classical methods optimise a deformation separately for every pair (slow: seconds to
>   hours); VoxelMorph trains a network once and then outputs the field in one forward pass.
> - The problem with a free displacement field: it can fold (det J ≤ 0), which no real
>   tissue does. The diffeomorphic variant guarantees an invertible map by construction.
> - The question of this project: how does the smoothness weight λ trade accuracy against
>   plausible deformations, and does the diffeomorphic version remove that trade-off?
> - Contributions, as a short list: from-scratch implementation checked against the official
>   protocol; λ sweep; diffeomorphic extension; classical baseline; second seed.

<video src="figures/registration_loop.mp4" poster="figures/registration_loop_poster.png"
       autoplay loop muted playsinline style="display:block; width:100%; margin:0 auto"></video>

> **[write]** Caption for the registration loop (10 s, `animation/registration_loop.py`). Facts:
> a real pair from the evaluation set (moving 0402, fixed 0401), one coronal slice at 1 mm; four
> structures outlined from the dataset's labels (lateral ventricles, hippocampus, thalamus,
> putamen), moving solid, fixed dashed. Laid over the fixed image at half opacity the two brains
> do not line up: edges double and the outlines miss. The moving image is then deformed by this
> project's diffeomorphic network (λ = 0.1), shown along its flow $$\exp(a\,v)$$ for $$a$$ from 0
> to 1, so every frame is a real partial deformation; the outlines settle onto the fixed ones
> and the overlay sharpens. Dice of the four structures on this slice: 0.56 → 0.79 (the
> network's mean over all 35 structures and 19 pairs is 0.720, Table 1). Registration only ever
> sees the images; the labels are used for scoring.

## 2. Methods

### 2.1 Data and split

> **[write]** Cover:
> - Learn2Reg 2021 Task 3 (OASIS, prepared by Hoopes and Dalca for HyperMorph): T1 brain MRI,
>   skull-stripped, affinely aligned, 160×224×192 at 1 mm, 35 anatomical labels.
>   Release v1.1 of the dataset: 414 labelled subjects.
> - Split by subject, fixed before any training: train 0001-0384 (384 subjects, about 147,000
>   ordered pairs), selection 0385-0394 (90 pairs, only used to pick the checkpoint and to tune
>   Demons), report on the 19 official validation pairs (fixed 0395-0413, moving the next
>   subject), never seen in training or selection.
> - Training at half resolution (80×112×96, 2 mm); every score is computed at 1 mm (field
>   upsampled, original labels warped with nearest neighbour), so numbers are on the same scale
>   as the challenge and the published results.
> - Labels are never used in training: they are an independent check.

### 2.2 Model and loss

> **[write]** Cover, with the equations below:
> - A U-Net (272,003 parameters) takes the moving and fixed image (2 channels) and outputs a
>   3-channel displacement field $$u$$.
> - Spatial transformer: the moving image is resampled at $$x + u(x)$$ with trilinear
>   interpolation (grid_sample), which is differentiable, so the whole thing trains end to end.
> - Loss: image similarity after warping plus λ times a smoothness penalty on the field.
> - Training: Adam, learning rate 1e-3, batch of one pair, 4,000 steps, gradient clipping at 1.0;
>   checkpoint with the lowest selection-pair image error is kept.
> - λ swept over 2, 0.5, 0.1, 0.03.

$$
\mathcal{L}(F, M) = \frac{1}{|\Omega|}\sum_{x \in \Omega} \big(F(x) - M(x + u(x))\big)^2
\;+\; \lambda \,\frac{1}{|\Omega|}\sum_{x \in \Omega} \lVert \nabla u(x) \rVert^2
$$

### 2.3 Diffeomorphic extension

> **[write]** The physics story (this is where your background shows):
> - The network outputs a stationary velocity field $$v$$; the deformation is the flow of the
>   ODE below at $$t = 1$$, $$\varphi = \exp(v)$$.
> - Uniqueness of ODE solutions (Picard-Lindelöf) means two trajectories never cross, so
>   $$\varphi$$ is invertible; Liouville's formula gives $$\det J > 0$$ everywhere.
> - Computed by scaling and squaring: start from $$v / 2^7$$ (small, so a single step is
>   accurate) and compose the field with itself 7 times. Composition is done with the same
>   warp function, so it stays differentiable.
> - The smoothness loss is applied to $$v$$, so λ is not on the same scale as for the plain
>   network: compare diffeo and plain by outcome, not by λ.
> - Figure 1 shows the difference on a toy swirl.

$$
\frac{d\varphi_t(x)}{dt} = v\big(\varphi_t(x)\big), \quad \varphi_0(x) = x, \qquad
\det J_{\varphi_t}(x) = \exp\!\Big(\int_0^t \nabla \cdot v\big(\varphi_s(x)\big)\, ds\Big) > 0
$$

$$
\varphi_{1/2^7} \approx \mathrm{id} + \frac{v}{2^7}, \qquad
\varphi_{1/2^{k-1}} = \varphi_{1/2^{k}} \circ \varphi_{1/2^{k}} \quad (k = 7, \dots, 1)
$$

<video src="figures/diffeo_loop.mp4" poster="figures/diffeo_loop_poster.png"
       autoplay loop muted playsinline style="display:block; width:70%; margin:0 auto"></video>

> **[write]** Caption for the loop (13 s, `animation/diffeo_loop.py`). Facts: one 2D swirl
> field used two ways. Plain, $$x \mapsto x + u(x)$$: each point jumps along one straight arrow; the
> jumps overshoot the curve and 14 % of the area folds (red). Diffeomorphic,
> $$x \mapsto x + \int_0^1 v(x_t)\,dt \approx x + \sum_k v(x_k)\,\Delta t$$ with $$x_0 = x$$: the
> same field is a velocity; each point takes 10 small steps ($$\Delta t = 1/10$$), each along
> $$v$$ where it has got to, stacked tip to tail; their sum (blue) is the final displacement,
> and nothing folds. The integral is over time along the point's path, not over space.
> VoxelMorph computes the same map by scaling and squaring (7 compositions of $$v/2^7$$).

### 2.4 Classical baseline: diffeomorphic Demons

> **[write]** Cover:
> - SimpleITK's diffeomorphic Demons (Vercauteren et al. 2009) on the same half-resolution
>   images, field upsampled and scored exactly like the networks.
> - Only the field smoothing σ was tuned, by Dice on 9 selection pairs (0385-0394): σ ∈ {0.5,
>   0.75, 1, 1.5, 2} at 100 iterations and σ ∈ {0.5, 0.75, 1} at 200; chosen σ = 0.75, 100
>   iterations (selection Dice 0.717; 200 iterations scored lower).
> - Tuning on labels gives Demons an advantage the networks did not get, so the comparison
>   is conservative for the networks.

### 2.5 Evaluation

> **[write]** Cover:
> - Learn2Reg metrics on the 19 pairs: Dice over 35 labels (a label missing from either scan
>   is left out), DSC30, HD95, SDlogJ; plus folded voxels (det J ≤ 0) inside the brain mask,
>   image MSE at 1 mm, and runtime.
> - Where the implementation differs from the challenge code: HD95 is the plain 95th
>   percentile over surface voxels (the challenge weights by surface area); DSC30 is reported
>   both as the 30th percentile of per-pair Dice (challenge code) and as the mean of the lowest
>   30 % of pair×structure Dice (the definition that gives 0.30 for no registration, close to
>   the challenge's 0.27 on its test set).
> - Protocol check: no-registration Dice 0.572 here vs 0.56 reported by the challenge on its
>   test set.
> - Paired comparisons over the 19 pairs: paired t-test and Wilcoxon signed-rank.

## 3. Results

### 3.1 Main comparison

| method | Dice | worst pair | HD95 (mm) | SDlogJ | folded voxels (%) | pairs with folds | s / pair, GPU | s / pair, CPU (4 threads) |
|---|---|---|---|---|---|---|---|---|
| no registration | 0.572 ± 0.052 | 0.452 | 4.09 | 0 | 0 | 0/19 | - | - |
| Demons (σ = 0.75, 100 it.) | 0.719 ± 0.078 | 0.529 | 3.03 | 0.068 | 0 | 0/19 | - | 6.1 |
| plain, λ = 2 | 0.601 ± 0.050 | | 3.84 | 0.008 | 0 | 0/19 | 0.28 | ≈ 4 |
| plain, λ = 0.5 | 0.680 ± 0.037 | | 3.15 | 0.021 | 0 | 0/19 | 0.26 | ≈ 4 |
| plain, λ = 0.1 | 0.715 ± 0.037 | 0.646 | 2.88 | 0.047 | 0.038 | 19/19 | 0.29 | ≈ 4 |
| plain, λ = 0.03 | 0.721 ± 0.048 | 0.615 | 2.84 | 0.074 | 0.449 | 19/19 | 0.28 | ≈ 4 |
| **diffeo, λ = 0.1** | **0.720 ± 0.035** | **0.657** | **2.83** | **0.042** | **0** | **0/19** | 0.34 | ≈ 4 |
| diffeo, λ = 0.03 | 0.718 ± 0.049 | 0.622 | 2.85 | 0.059 | 0 | 0/19 | 0.33 | ≈ 4 |
| plain, λ = 0.1, seed 1 † | 0.692 ± 0.046 | 0.627 | 3.12 | 0.044 | 0.015 | 18/19 | 0.30 | ≈ 4 |
| plain, λ = 0.03, seed 1 | 0.713 ± 0.053 | 0.618 | 2.94 | 0.074 | 0.525 | 19/19 | 0.31 | ≈ 4 |
| diffeo, λ = 0.1, seed 1 | 0.714 ± 0.038 | 0.640 | 2.85 | 0.043 | 0 | 0/19 | 0.33 | ≈ 4 |
| VoxelMorph-huge, full res. (published) | 0.847 ± 0.014 | | 1.55 | 0.133 | | | | |
| TransMorph-Large, full res. (published) | 0.862 ± 0.014 | | 1.43 | | | | | |

> **[write]** Caption for Table 1. Facts: mean ± SD over the 19 official validation pairs,
> scored at 1 mm; SDlogJ as computed by the Learn2Reg code; folded voxels inside the fixed brain
> mask; GPU = M2 GPU, CPU = 4 threads of the same M2 for every method; published rows from
> Chen et al. 2022 on the same 19 pairs. The full table (DSC30, image MSE, pairs improved) is in
> `docs/figures/metrics_table.md`. Seed-1 rows: the same configuration retrained with another
> seed (initial weights and training-pair order); † blew up during training, kept checkpoint
> from step 1,500. CPU time was measured for the seed-0 runs; the seed-1
> runs are the same network.

![Dice, folding and SDlogJ against λ](figures/fig2_accuracy_regularity.png)

> **[write]** Caption for Figure 2 (accuracy vs regularity) and the paragraph that reads it:
> - Plain: Dice rises as λ falls (0.601 → 0.680 → 0.715 → 0.721) but folding appears below
>   λ = 0.5 and jumps to 0.45 % at λ = 0.03; SDlogJ rises the same way.
> - Diffeo: Dice 0.720 / 0.718 at λ = 0.1 / 0.03 with zero folded voxels in every pair.
> - Demons (dotted line): 0.719, no folds.
> - Below λ ≈ 0.1 the plain network keeps reducing image error (MSE 6.97 → 4.98 ×10⁻³, i.e.
>   61 % → 72 % below no registration) while Dice gains only +0.006 (15/19 pairs, Wilcoxon
>   p = 0.087): a looser field buys image similarity, not anatomy, plus folds.
> - Folded voxels per pair: plain λ0.03 median 8,930 (range 3,926-16,770), plain λ0.1 median
>   523 (14-4,973), both in all 19 pairs; diffeo 0 in every pair (det J stays positive).

### 3.2 Statistical comparison

> **[write]** One short paragraph with these paired results over the 19 pairs:
> - diffeo λ0.1 − plain λ0.1: +0.0052 Dice, better on 12/19, t-test p = 0.046, Wilcoxon p = 0.073.
> - plain λ0.03 − diffeo λ0.1: +0.0011 (not significant).
> - diffeo λ0.03 − plain λ0.03: −0.0029, p = 0.21. diffeo λ0.03 − diffeo λ0.1: −0.0019, p = 0.89.
> - Each network vs Demons: differences −0.004 to +0.002, all p > 0.37.
> - Second seed (Table 1; full table in `docs/figures/seed_table.md`): the same configuration retrained with seed 1
>   scores lower by 0.0086 (plain λ0.03, 13/19 pairs, Wilcoxon p = 0.036) and 0.0065 (diffeo
>   λ0.1, p = 0.16). Plain λ0.1 drops by 0.023, but that seed-1 run blew up at step 1,750 and
>   its kept checkpoint is from step 1,500, so it is not a clean replicate.
> - Within each seed, plain λ0.03 − diffeo λ0.1 is +0.0010 (seed 0) and −0.0011 (seed 1), both
>   p = 0.68; averaged over the two seeds both are 0.717.
> - So training randomness moves Dice by about 0.008: more than every plain vs diffeo difference
>   at λ ≤ 0.1, including the +0.005 above (seed 0 only). The per-pair tests do not include this
>   source of variance: two seeds of one configuration already "differ" at p = 0.036.
> - Seed-averaged networks vs Demons: −0.002 (plain λ0.03, p = 0.35; diffeo λ0.1, p = 0.62).
> - What holds in both seeds: diffeo has 0 folds in every pair, plain λ0.03 folds in every pair
>   (0.45 % and 0.53 %); diffeo has the better worst pair (0.653 vs 0.618, seed-averaged) and
>   about half the SDlogJ (0.043 vs 0.074).

### 3.3 Per pair and per structure

![Dice per pair](figures/fig3_per_pair.png)

> **[write]** Figure 3 caption and reading:
> - Every network with λ ≤ 0.5 improves all 19 pairs; Demons improves 18/19 (0407 ← 0408
>   gets worse than no registration, 0.529).
> - Per-pair SD: 0.035 (diffeo λ0.1) and 0.048 (plain λ0.03) vs 0.078 for Demons; worst pair
>   0.657 vs 0.529. Same mean, but the networks are more consistent.
> - The hardest pair for the networks is 0406 ← 0407 (highlighted).

![Dice per structure](figures/fig4_per_structure.png)

> **[write]** Figure 4 caption and reading (left and right merged, 19 structures):
> - Plain λ0.03 is better on large, high-contrast structures: cortex 0.686 vs 0.625, cerebral
>   white matter 0.812 vs 0.767.
> - Diffeo λ0.1 is better on small deep structures: pallidum 0.829 vs 0.775, ventral DC 0.828
>   vs 0.808, accumbens 0.749 vs 0.730, putamen 0.840 vs 0.826.
> - Interpretation: the folding plain field can fit the folded cortical ribbon more closely;
>   the smooth invertible field keeps small structures intact.
> - Demons looks like plain: best on cortex (0.688) and white matter (0.803), weaker on deep
>   structures (pallidum 0.713, ventral DC 0.725, thalamus 0.817 vs 0.873 for diffeo).
> - Smallest and hardest: vessel (0.27-0.37) and inferior lateral ventricle (0.35-0.42).

### 3.4 Examples

![Median example registration](figures/fig5_example_median.png)

> **[write]** Figure 5 caption: median pair (fixed 0410, moving 0411), coronal slice 114 at 1 mm,
> chosen where the plain model folds most. Left: moving and fixed with five structures outlined,
> for reference. Middle: |fixed − moving| before (Dice 0.631) and |fixed − warped| after the
> diffeomorphic model (Dice 0.719), same colour scale. Right: det J of the plain λ0.03 field
> (8,930 folded voxels in this pair, outlined) and the diffeo λ0.1 field (0).

Lowest-Dice pair (fixed 0406, moving 0407, slice 97; Dice 0.525 → 0.657; plain 16,058 folded
voxels, diffeo 0): [figure 6](figures/fig6_example_worst.png).

### 3.5 Runtime and training cost

> **[write]** Cover:
> - One registration including upsampling to 1 mm: about 0.3 s on the M2 GPU for every
>   network; on the same 4 CPU threads, about 4 s for a network vs 6.1 s for Demons. The
>   speed advantage comes mostly from the GPU, not from the method; scaling and squaring adds
>   little at half resolution.
> - Training: about 2.4 h per 4,000-step run on the M2 (2.2 s/step), roughly 15 h for the six
>   main runs and 7.5 h for the three second-seed runs (22.2 h for nine runs). No paid compute.
> - Full resolution was measured and ruled out: one training step took 130 s and 13.4 GB of
>   GPU memory on a 16 GB machine (about 6 days for 4,000 steps).

## 4. Discussion

> **[write]** What can be claimed, and how strongly:
> 1. The pipeline works and follows the challenge protocol (no-registration Dice 0.572 vs 0.56).
> 2. The diffeomorphic network gives the same accuracy as the best plain network with zero
>    folds: the main result.
> 3. Below λ ≈ 0.1, loosening the plain field buys image similarity, not anatomy.
> 4. A 272k-parameter network matches tuned Demons in one forward pass, more consistently.
>
> What cannot be claimed:
> - Any ranking by Dice among the networks at λ ≤ 0.1: differences are ≤ 0.005, while retraining
>   with another seed moves Dice by 0.007-0.009.
> - Why we reach 54 % of VoxelMorph-huge's gain: it is larger, trained at full resolution and
>   much longer; this project did not separate those factors.
> - A precise optimal λ, or an equivalence between plain and diffeo λ.
> - Exact equality with challenge HD95 / DSC30 (implementation differences above).
>
> Limitations and next steps: MSE only (LNCC is the usual choice for MRI), half resolution,
> two seeds for three configurations and one for the rest, Adam instability late in training
> (loss spikes in plain λ0.5 at step 3,400 and diffeo λ0.03 at 2,890; blow-ups in the seed-1
> runs of plain λ0.1 at 1,750 and diffeo λ0.1 at 4,000; all kept checkpoints predate them, but
> the plain λ0.1 seed-1 one is from step 1,500; Appendix A). A lower learning rate or a decay
> schedule is the obvious fix.
> Close with the radiotherapy link if you want: contour propagation needs invertible,
> fold-free maps, which is what the diffeomorphic version gives.

## 5. Reproducibility

> **[write]** Short; point to the README for commands. Facts: weights for every run are in
> `results/half/`; `python run.py eval` re-scores all of them on the 19 pairs (about 20 min on
> an M2, needs the OASIS download); `python demons.py tune / report / cputime` reruns the
> baseline (about 25 min CPU); the tutorial notebook's QUICK mode trains a small version in
> about 2 minutes.

## References

1. G. Balakrishnan, A. Zhao, M. R. Sabuncu, J. Guttag, A. V. Dalca. VoxelMorph: a learning
   framework for deformable medical image registration. *IEEE Transactions on Medical
   Imaging* 38(8), 2019.
2. A. V. Dalca, G. Balakrishnan, J. Guttag, M. R. Sabuncu. Unsupervised learning of
   probabilistic diffeomorphic registration for images and surfaces. *Medical Image
   Analysis* 57, 2019.
3. A. Hering et al. Learn2Reg: comprehensive multi-task medical image registration
   challenge, dataset and evaluation in the era of deep learning. *IEEE Transactions on
   Medical Imaging* 42(3), 2023.
4. A. Hoopes, M. Hoffmann, B. Fischl, J. Guttag, A. V. Dalca. HyperMorph: amortized
   hyperparameter learning for image registration. *IPMI*, 2021.
5. J. Chen, E. C. Frey, Y. He, W. P. Segars, Y. Li, Y. Du. TransMorph: Transformer for
   unsupervised medical image registration. *Medical Image Analysis* 82, 2022.
6. T. Vercauteren, X. Pennec, A. Perchant, N. Ayache. Diffeomorphic demons: efficient
   non-parametric image registration. *NeuroImage* 45(1), 2009.
7. V. Arsigny, O. Commowick, X. Pennec, N. Ayache. A Log-Euclidean framework for statistics
   on diffeomorphisms. *MICCAI*, 2006.
8. O. Ronneberger, P. Fischer, T. Brox. U-Net: convolutional networks for biomedical image
   segmentation. *MICCAI*, 2015.
9. M. Jaderberg, K. Simonyan, A. Zisserman, K. Kavukcuoglu. Spatial transformer networks.
   *NeurIPS*, 2015.
10. B. C. Lowekamp, D. T. Chen, L. Ibáñez, D. Blezek. The design of SimpleITK. *Frontiers
    in Neuroinformatics* 7, 2013.
11. D. S. Marcus et al. Open Access Series of Imaging Studies (OASIS): cross-sectional MRI
    data in young, middle aged, nondemented, and demented older adults. *Journal of
    Cognitive Neuroscience* 19(9), 2007.

Data were provided by OASIS. OASIS-1: Cross-Sectional: Principal Investigators: D. Marcus,
R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910,
P20 MH071616, U24 RR021382.

## Appendix A. Training curves

![Training curves](figures/fig1_training.png)

> **[write]** Caption: training loss (grey, running median of 100 steps) and validation loss
> (colour, the 90 held-out selection pairs, every 250 steps) for each run; both are the image
> MSE term. Ring = checkpoint kept (lowest validation loss). Two late loss spikes (plain λ0.5 at
> step 3,400, diffeo λ0.03 at 2,890): the gradient norm sits near 0.005-0.05 for most of
> training, then jumps far past the clipping threshold of 1.0; clipping rescales the gradient
> but Adam's per-parameter normalisation still takes an oversized step. Both kept checkpoints
> predate the spikes. The seed-1 blow-ups behave the same way (gradient norm 86 for plain λ0.1
> at step 1,639; 355 for diffeo λ0.1 at 3,917).
