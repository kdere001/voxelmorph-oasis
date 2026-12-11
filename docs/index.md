---
layout: default
title: Diffeomorphic Registration of Brain MRI
---

Kaan Dere · [code](https://github.com/kdere001/voxelmorph-oasis) ·
[results notebook](https://github.com/kdere001/voxelmorph-oasis/blob/main/results.ipynb)

## Abstract

Deformable registration finds the spatial map that aligns one image with another. This project
reimplements VoxelMorph from scratch in PyTorch: a small U-Net (272k parameters) that predicts
the deformation between two brain MRI scans of different people in a single forward pass,
trained only on image similarity and a smoothness penalty, never on labels. It also implements
the diffeomorphic variant, in which the network predicts a velocity field that is integrated by
scaling and squaring. On the Learn2Reg 2021 OASIS task (414 subjects, scored at 1 mm on the 19
official validation pairs), the diffeomorphic network raises Dice over 35 brain structures from
0.572 to 0.720 with no folded voxels in any pair; the best plain network reaches the same Dice
(0.721) only by folding 0.45 % of brain voxels. Both match a tuned diffeomorphic Demons baseline
(0.719) with less spread across pairs, and recover about 54 % of the Dice gain of the much larger
published VoxelMorph-huge. A second training seed confirms the picture (0.717 for both) and shows
that run-to-run variation (about 0.008) exceeds the plain–diffeomorphic gap: the result is equal
accuracy without folding, not higher accuracy.

## 1. Introduction

Comparing anatomy across people needs a common coordinate system. Registration provides it: it
maps one scan onto another so that the same structures line up, which underlies atlas-based
segmentation, population studies and the measurement of change over time. In radiotherapy,
contours drawn on a planning scan are carried to later scans by deformable registration so that
treatment can follow the patient's changing anatomy; an error in the map becomes an error in
where the dose goes.

Classical methods such as Demons solve an optimisation problem separately for every pair of
images, which takes seconds to hours per pair. VoxelMorph [1] turns registration into a learning
problem. A network is trained once, without labels, on many pairs, and afterwards predicts the
deformation for a new pair in one forward pass.

A network that outputs a free displacement field has no reason to produce a physically plausible
map. It can fold, meaning the neighbouring points can cross. This makes the Jacobian determinant $$\det J$$ zero or
negative, and the map is no longer invertible, which no real tissue does. The usual remedy is a
smoothness penalty with weight $$\lambda$$, which trades accuracy against regularity. The
diffeomorphic variant [2] instead rules folding out by construction.

This project asks how $$\lambda$$ trades accuracy against plausible deformations, and whether the
diffeomorphic formulation removes that trade-off. Its contributions are:

- a from-scratch implementation, checked against the official Learn2Reg protocol;
- a sweep of the smoothness weight for the plain network (four values) and the diffeomorphic one (two);
- the diffeomorphic extension, computed by scaling and squaring;
- a classical baseline tuned on separate pairs and timed on the same hardware;
- a second training seed for the headline configurations.

<video src="figures/registration_loop.mp4" poster="figures/registration_loop_poster.png"
       autoplay loop muted playsinline style="display:block; width:100%; margin:0 auto"></video>

*Animation 1. Registration of one real evaluation pair (moving #0402, fixed #0401), one coronal
slice at 1 mm. Four structures are outlined from the dataset's labels: moving solid, fixed dashed.
Laid over the fixed image at half opacity, the brains do not line up: edges double and the outlines
miss. The moving image is then deformed by this project's diffeomorphic network along its own flow,
$$\exp(a\,v)$$ for $$a$$ from 0 to 1, so every frame is a real partial deformation. The outlines
settle onto the fixed ones (Dice of these four structures on this slice: 0.56 → 0.79). The network
only ever sees the images; the labels are used for scoring.*

## 2. Methods

### 2.1 Data and split

The data are the OASIS brain MRI scans of Learn2Reg 2021 Task 3 [3], prepared by Hoopes and Dalca
for HyperMorph [4]: T1-weighted, skull-stripped and affinely aligned, 160×224×192 voxels at 1 mm,
with 35 anatomical labels (release v1.1, 414 labelled subjects [11]). The split is by subject and
was fixed before any training. Subjects #0001–#0384 are used for training, which gives about 147,000
ordered pairs. Subjects #0385–#0394 (90 pairs) are used only to choose the checkpoint and to tune the
baseline. Results are reported on the 19 official validation pairs (fixed #0395–#0413, moving the next
subject), which were not used before the final scoring.

The networks are trained at half resolution (80×112×96, 2 mm voxels). Every score is computed at
1 mm: the predicted field is upsampled and the original labels are warped with nearest-neighbour
interpolation, as in the challenge's evaluation code, so the numbers are on the same scale as the
published results. Labels never enter training, so they give an independent check of the
alignment.

### 2.2 Model and loss

A U-Net [8] with 272,003 parameters takes the moving image $$M$$ and the fixed image $$F$$ as two
input channels and outputs a three-channel displacement field $$u$$. A spatial transformer [9]
resamples the moving image at $$x + u(x)$$ with trilinear interpolation; because this resampling
is differentiable, the whole model trains end to end. The loss is the mean squared intensity
difference after warping plus $$\lambda$$ times the mean squared spatial derivative of the field:

$$
\mathcal{L}(F, M) = \frac{1}{|\Omega|}\sum_{x \in \Omega} \big(F(x) - M(x + u(x))\big)^2
\;+\; \frac{\lambda}{3} \sum_{d=1}^{3} \frac{1}{|\Omega|}\sum_{x \in \Omega} \lVert \partial_d u(x) \rVert^2
$$

Here $$\Omega$$ is the set of voxels of the image grid and $$|\Omega|$$ their number, and
$$\partial_d u$$ is the finite difference of the field between neighbouring voxels along axis
$$d$$.

Training uses Adam with learning rate $$10^{-3}$$, one pair per step, 4,000 steps and gradient
clipping at norm 1.0. The checkpoint with the lowest image error on the 90 selection pairs is kept
(Appendix A). For the plain network $$\lambda$$ takes the values 2, 0.5, 0.1 and 0.03.

### 2.3 Diffeomorphic extension

In the diffeomorphic variant the network's output is read as a stationary velocity field $$v$$.
Each point $$x$$ is carried along a trajectory $$\varphi_x(t)$$ that solves the ordinary
differential equation below: $$t$$ is the variable of the equation and $$x$$ is the starting
point. Taking every point's position at a fixed time gives the map
$$\varphi_t : x \mapsto \varphi_x(t)$$, and the deformation is the map at $$t = 1$$, written
$$\varphi = \varphi_1 = \exp(v)$$. Two properties follow from the ODE. By uniqueness of solutions
(Picard–Lindelöf), two trajectories never cross, so $$\varphi$$ is invertible. By Liouville's
formula, the Jacobian determinant is the exponential of the divergence accumulated along the
trajectory, so it stays strictly positive everywhere:

$$
\frac{d\varphi_x(t)}{dt} = v\big(\varphi_x(t)\big), \quad \varphi_x(0) = x, \qquad
\det J_{\varphi_t}(x) = \exp\!\Big(\int_0^t \nabla \cdot v\big(\varphi_x(s)\big)\, ds\Big) > 0
$$

The flow is computed by scaling and squaring [7]. The field is first divided by $$2^7$$, which is
small enough that a single step is accurate, and then composed with itself seven times. Each
composition uses the same warp function as the image, so the computation stays differentiable:

$$
\varphi_{1/2^7} \approx \mathrm{id} + \frac{v}{2^7}, \qquad
\varphi_{1/2^{k-1}} = \varphi_{1/2^{k}} \circ \varphi_{1/2^{k}} \quad (k = 7, \dots, 1)
$$

The smoothness penalty is applied to $$v$$, not to the final displacement, so the same
$$\lambda$$ does not mean the same strength in the two models; they are compared by outcome, not by
$$\lambda$$. The diffeomorphic network is trained with $$\lambda$$ = 0.1 and 0.03.

<video src="figures/diffeo_loop.mp4" poster="figures/diffeo_loop_poster.png"
       autoplay loop muted playsinline style="display:block; width:70%; margin:0 auto"></video>

*Animation 2. One 2D swirl field used two ways, on the same row of points. Plain,
$$x \mapsto x + u(x)$$: each point jumps along its own straight arrow. Neighbouring straight paths
cross (red marks), the row folds back on itself, and on the whole grid 14 % of the area folds (red).
Diffeomorphic, $$x \mapsto x + \int_0^1 v(x_t)\,dt \approx x + \sum_k v(x_k)\,\Delta t$$ with
$$x_0 = x$$: the same field is a velocity, and each point takes 10 small steps, each along the field
where it has got to. The steps stack tip to tail and their sum (blue) is the final displacement; the
paths curve and never cross, the row winds into a spiral, and nothing folds.*

### 2.4 Classical baseline: diffeomorphic Demons

The baseline is SimpleITK's [10] diffeomorphic Demons [6], run on the same half-resolution images,
with its field upsampled and scored exactly like the networks'. Only the field smoothing
$$\sigma$$ and the number of iterations were tuned, by Dice on nine of the selection pairs (#0385–#0394):
$$\sigma \in \{0.5, 0.75, 1, 1.5, 2\}$$ at 100 iterations and $$\sigma \in \{0.5, 0.75, 1\}$$ at 200.
The chosen setting is $$\sigma = 0.75$$ with 100 iterations (selection Dice 0.717); 200 iterations
scored lower. Tuning on labels gives Demons an advantage the networks did not get, so the
comparison is conservative for the networks.

### 2.5 Evaluation

The metrics follow the challenge. Dice measures overlap: for each of the 35 labels it is twice the
volume shared by the warped and the fixed structure divided by the sum of their volumes, averaged
over labels (a label missing from either scan is left out). The 95th-percentile Hausdorff distance
(HD95) measures how far the boundaries still are from each other, in millimetres: for every boundary
voxel of the warped structure it takes the distance to the nearest boundary voxel of the fixed one,
and the other way round, keeps the 95th percentile of each set so that a few stray voxels do not
dominate, takes the larger of the two, and averages over labels. The standard deviation of the log
Jacobian determinant (SDlogJ) measures how unevenly the map stretches and compresses tissue. In
addition I report the share of brain voxels where the map folds ($$\det J \le 0$$, inside the fixed
brain mask), the image MSE at 1 mm, and the time per registration. One detail differs from the
challenge code: HD95 takes the plain percentile over boundary voxels, whereas the challenge weights
each boundary element by its area. As a check of the protocol, no registration gives Dice 0.572
here, against 0.56 reported by the challenge on its test set. Methods are compared over the 19 pairs
with paired t-tests and Wilcoxon signed-rank tests.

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

*Table 1. Mean ± SD over the 19 official validation pairs, scored at 1 mm. Folded voxels are
counted inside the fixed brain mask. Times are for one registration including upsampling to 1 mm,
on the M2 GPU or on 4 CPU threads of the same machine for every method (CPU time was measured for
the seed-0 runs; the seed-1 runs are the same network). Seed-1 rows retrain the same configuration
with another seed, which changes the initial weights and the order of the training pairs; † this run
blew up during training and its kept checkpoint is from step 1,500. Published rows are from Chen et
al. [5] on the same 19 pairs.*

![Dice, folding and SDlogJ against λ](figures/fig2_accuracy_regularity.png)

*Figure 1. Dice, folded brain voxels and SDlogJ against the smoothness weight, mean ± SD over the
19 pairs. Dotted: tuned Demons; dashed: no registration.*

For the plain network, Dice rises as $$\lambda$$ falls (0.601, 0.680, 0.715, 0.721), but folding
appears below $$\lambda$$ = 0.5 and grows to 0.45 % of brain voxels at $$\lambda$$ = 0.03, with
SDlogJ rising the same way (Figure 1). In absolute terms that is a median of 8,930 folded voxels per
pair at $$\lambda$$ = 0.03 (range 3,926–16,770) and 523 at $$\lambda$$ = 0.1, in every one of the
19 pairs. The diffeomorphic network reaches the same accuracy, Dice 0.720 and 0.718 at
$$\lambda$$ = 0.1 and 0.03, with no folded voxel in any pair. Below $$\lambda \approx 0.1$$ the
plain network mostly buys image similarity rather than anatomy: its image error falls from 6.97 to
4.98 × 10⁻³ (from 61 % to 72 % below no registration), while Dice gains only 0.006 (better on 15 of
19 pairs, Wilcoxon p = 0.087). The diffeomorphic model reaches the same Dice at a higher image error
(7.60 × 10⁻³), so lower image error does not by itself mean better anatomical alignment.

### 3.2 Statistical comparison

At equal $$\lambda$$ = 0.1, the diffeomorphic network scores 0.0052 higher than the plain one
(better on 12 of 19 pairs; paired t-test p = 0.046, Wilcoxon p = 0.073). The best plain and best
diffeomorphic networks are indistinguishable (plain $$\lambda$$ = 0.03 minus diffeo
$$\lambda$$ = 0.1: +0.0011), and so are the two diffeomorphic runs (−0.0019, p = 0.89). Every
network with $$\lambda \le 0.1$$ is within −0.004 to +0.002 of Demons (all p > 0.37).

The second seed puts these differences in proportion. Retraining the same configuration lowers
Dice by 0.0086 for plain $$\lambda$$ = 0.03 (13 of 19 pairs, Wilcoxon p = 0.036) and by 0.0065 for
diffeo $$\lambda$$ = 0.1 (p = 0.16). Plain $$\lambda$$ = 0.1 drops by 0.023, but that run blew up
at step 1,750 and is not a clean replicate. Within each seed, plain $$\lambda$$ = 0.03 and diffeo
$$\lambda$$ = 0.1 differ by +0.0010 and −0.0011 (both p = 0.68), and averaged over the two seeds
both score 0.717, against 0.719 for Demons (p = 0.35 and 0.62). Training randomness therefore moves
Dice by about 0.008, more than any difference between the networks at $$\lambda \le 0.1$$,
including the +0.005 above. The per-pair tests do not include this source of variance: two seeds of
one configuration already "differ" at p = 0.036. What holds in both seeds is the structure of the
deformation: the diffeomorphic network has no folds in any pair, the plain $$\lambda$$ = 0.03
network folds in every pair (0.45 % and 0.53 %), and the diffeomorphic network has the better worst
pair (0.653 vs 0.618, averaged over seeds) and about half the SDlogJ (0.043 vs 0.074).

### 3.3 Per pair and per structure

![Dice per pair](figures/fig3_per_pair.png)

*Figure 2. Dice of each of the 19 pairs (dots, one grey line per pair) and the mean (bar) for every
method. The dark line is the pair with the lowest Dice under the diffeomorphic network.*

The means hide a difference in consistency (Figure 2). Every network with $$\lambda \le 0.5$$
improves all 19 pairs, while Demons improves 18 and makes one worse than no registration
(#0407 ← #0408, Dice 0.529). The spread across pairs is 0.035 for the diffeomorphic network and 0.048
for the plain one, against 0.078 for Demons, and the worst pair scores 0.657 against 0.529. The
networks and Demons have the same mean, but the networks are more reliable. Boundary distances tell
the same story: on average HD95 is 2.83 mm for the diffeomorphic network against 3.03 mm for Demons
(better on 11 of 19 pairs, Wilcoxon p = 0.42), but in the worst pair Demons leaves boundaries
4.62 mm apart against 3.93 mm. The hardest pair for the networks is #0406 ← #0407.

![Dice per structure](figures/fig4_per_structure.png)

*Figure 3. Dice per anatomical structure (left and right merged), mean over the 19 pairs, sorted by
the diffeomorphic network; right, mean structure volume.*

The two networks fail differently (Figure 3). The plain $$\lambda$$ = 0.03 network is better on
large, high-contrast structures: cerebral cortex 0.686 against 0.625, cerebral white matter 0.812
against 0.767. The diffeomorphic network is better on small deep structures: pallidum 0.829 against
0.775, ventral diencephalon 0.828 against 0.808, accumbens 0.749 against 0.730, putamen 0.840
against 0.826. A plausible reading is that the folding field can follow the convoluted cortical
ribbon more closely, while the smooth invertible field keeps small structures intact. Demons
resembles the plain network: best on cortex (0.688) and white matter (0.803), weaker on deep
structures (pallidum 0.713, ventral diencephalon 0.725, thalamus 0.817 against 0.873 for the
diffeomorphic network). The smallest structures are the hardest for every method: vessel (0.27–0.37)
and inferior lateral ventricle (0.35–0.42).

### 3.4 Examples

![Median example registration](figures/fig5_example_median.png)

*Figure 4. The pair with the median Dice (fixed #0410, moving #0411), coronal slice 114 at 1 mm, chosen
where the plain model folds most. Left: moving and fixed images with five structures outlined.
Middle: absolute difference to the fixed image before registration (Dice 0.631) and after the
diffeomorphic network (Dice 0.719), same colour scale. Right: $$\det J$$ of the plain
$$\lambda$$ = 0.03 field, with its 8,930 folded voxels in this pair outlined, and of the
diffeomorphic $$\lambda$$ = 0.1 field, which has none.*

The lowest-Dice pair (fixed #0406, moving #0407, slice 97; Dice 0.525 → 0.657; 16,058 folded voxels
for the plain network, none for the diffeomorphic one) is shown in
[Figure 5](figures/fig6_example_worst.png).

### 3.5 Runtime and training cost

One registration, including upsampling the field to 1 mm, takes about 0.3 s for every network on
the M2 GPU. On the same four CPU threads a network takes about 4 s and Demons 6.1 s, so at this
resolution much of the measured speed-up comes from the GPU; scaling and squaring adds little. Each
4,000-step training run took about 2.4 h on the M2 (2.2 s per step): about 15 h for the six main
runs and 7.5 h for the three second-seed runs, 22.2 h in total, with no paid compute. Full
resolution was measured and ruled out on this machine: one training step took 130 s and 13.4 GB of
GPU memory on a 16 GB machine, which would be about six days for 4,000 steps.

The two approaches spend their computation at different times. Demons solves an optimisation
problem for every new pair: each of its 100 iterations computes a correction from the intensity
difference and the image gradient at every voxel, adds it to the field and smooths the result, and
the next pair starts again from the identity. The network pays for this optimisation once, during
training, over many pairs; registering a new pair is then a fixed sequence of convolutions (plus
seven compositions for the diffeomorphic model), with no iterations and no convergence check, which
suits a GPU well. Training parallelises too, since pairs are independent and a batch can be split
across GPUs; on one or two dedicated GPUs with more memory than the M2, full-resolution training
would no longer be limited by memory (not measured here).

For $$N$$ pairs the network costs $$T_\text{train} + N\,t_\text{net}$$ and Demons
$$N\,t_\text{Demons}$$. Both per-pair times grow roughly with the number of voxels, so going from
2 mm to 1 mm multiplies them by about 8 (for Demons at a fixed number of iterations; finer images
usually need more). Table 2 puts the measured times next to these estimates and to published 1 mm
times for VoxelMorph and two widely used classical tools.

| method | per pair, 2 mm (measured) | per pair, 1 mm | 1,000 pairs at 1 mm |
|---|---|---|---|
| network, GPU | 0.3 s | 0.45 s (published VoxelMorph [2]) | ≈ 8 min |
| network, CPU (4 threads) | ≈ 4 s | ≈ 30 s (estimate; 57 s published [2]) | ≈ 8 h |
| Demons, CPU (4 threads) | 6.1 s | ≈ 50 s (estimate, 100 iterations) | ≈ 14 h |
| NiftyReg, CPU | - | 2,347 s (published [2]) | ≈ 27 days |
| ANTs SyN, CPU | - | 9,059 s (published [2]) | ≈ 105 days |

*Table 2. Registration time per pair. 2 mm: measured on the M2 (Table 1). 1 mm: this project's
times scaled by the eightfold voxel count, or published times from Dalca et al. [2], measured on
different hardware. Training time (2.4 h per run here) is paid once and is not included.*

The network's advantage is in throughput and waiting time, not in a single registration done once:
on this laptop at 2 mm, the 2.4 h of training pays for itself against Demons only after about 1,500
registrations. The advantage grows with resolution and against slower classical methods: at 1 mm a
published VoxelMorph registers a pair in under half a second on a GPU, where ANTs SyN takes about
2.5 hours on a CPU [2]. Where the result is needed while the patient waits, as in online adaptive
radiotherapy, that difference decides which method can be used at all. The speed is not bought with
reliability either: at the same mean Dice, the networks improved all 19 pairs, while Demons made one
pair worse than no registration (Figure 2).

## 4. Discussion

Four claims are supported. First, the pipeline works and follows the challenge protocol: no
registration scores 0.572 here against 0.56 on the challenge's test set. Second, and the main
result, the diffeomorphic network matches the accuracy of the best plain network with no folding at
all, and this holds across two seeds. Third, below $$\lambda \approx 0.1$$, loosening the plain field
buys image similarity rather than anatomy, at the cost of folds. Fourth, against the
optimisation-based baseline, the learned approach is the more promising one on two counts while
matching its mean accuracy (0.720 against 0.719). It is more consistent: every network with
$$\lambda \le 0.5$$ improved all 19 pairs, with less spread across pairs (0.035–0.048 against
0.078) and a better worst pair (0.657 against 0.529), while tuned Demons made one pair worse than no
registration. It is also faster where it matters: a new pair takes one forward pass of about 0.3 s
on a GPU instead of a fresh optimisation, and since the optimisation was paid for once in training,
the gap widens with the number of pairs and with resolution (Table 2). On a CPU at 2 mm the gap is
modest (4 s against 6.1 s), and training pays for itself only after about 1,500 registrations.

Several things cannot be claimed. Dice does not rank the networks at $$\lambda \le 0.1$$: their
differences are at most 0.005, while retraining with another seed moves Dice by 0.007–0.009. Nor
can this project say why it reaches about 54 % of VoxelMorph-huge's gain: that model is larger,
trained at full resolution and for much longer, and these factors were not separated. The sweep
does not locate a precise optimal $$\lambda$$, and plain and diffeomorphic $$\lambda$$ values are not
equivalent. HD95 is close to, but not identical with, the challenge's implementation.

The main limitations are the loss and the scale. Image similarity is MSE, whereas local normalised
cross-correlation is the usual choice for MRI; training is at half resolution, with a small model
and 4,000 steps; three configurations have two seeds and the rest one. Training was also unstable
late in some runs: loss spikes in plain $$\lambda$$ = 0.5 at step 3,400 and diffeo
$$\lambda$$ = 0.03 at step 2,890, and blow-ups in the seed-1 runs of plain $$\lambda$$ = 0.1 at step
1,750 and diffeo $$\lambda$$ = 0.1 at step 4,000. All kept checkpoints predate these events, but the
plain $$\lambda$$ = 0.1 seed-1 checkpoint is from step 1,500 (Appendix A).

None of these limits is built into the code. Resolution is a single setting (`shape` in `run.py`),
runs resume from their last checkpoint and train longer when their `steps` is raised, and a finer
$$\lambda$$ sweep or more seeds means adding entries to the list of experiments. With a larger GPU,
the same code can train at full resolution, for longer and over a finer grid of $$\lambda$$ values,
which is what locating the optimal $$\lambda$$ and closing part of the gap to VoxelMorph-huge would
need.

For the application that motivated this project, the main result is the useful one. Carrying
contours from one scan to another in radiotherapy needs a map that is invertible and does not fold,
and the diffeomorphic network provides that at no cost in accuracy. For clinical use, the AAPM Task Group 132
report [12] recommends checking a deformable registration with contour overlap, surface distance
and the Jacobian determinant, the last specifically to catch physically impossible deformations.
These are the quantities reported here, and the diffeomorphic network passes the Jacobian check by
construction rather than by inspection. TG-132's numeric tolerances are set for scans of the same
patient, so the inter-subject numbers here are not a clinical validation.

## 5. Reproducibility

The weights of every run are in `results/half/`, and the
[README](https://github.com/kdere001/voxelmorph-oasis#reproduce) lists the commands.
`python run.py eval` re-scores all models on the 19 pairs in about 20 minutes on an M2 (it needs
the OASIS download), and `python demons.py tune`, `report` and `cputime` rerun the baseline in
about 25 minutes on the CPU. The tutorial notebook's QUICK mode trains a small version in about
two minutes.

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
12. K. K. Brock, S. Mutic, T. R. McNutt, H. Li, M. L. Kessler. Use of image registration and
    fusion algorithms and techniques in radiotherapy: Report of the AAPM Radiation Therapy
    Committee Task Group No. 132. *Medical Physics* 44(7), e43–e76, 2017.

Data were provided by OASIS. OASIS-1: Cross-Sectional: Principal Investigators: D. Marcus,
R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910,
P20 MH071616, U24 RR021382.

## Appendix A. Training curves

![Training curves](figures/fig1_training.png)

*Figure A1. Training loss (grey, running median of 100 steps) and validation loss (colour, the 90
held-out selection pairs, every 250 steps) for each run; both are the image-MSE term of the loss.
The ring marks the checkpoint kept (lowest validation loss). The two late loss spikes (plain
$$\lambda$$ = 0.5 at step 3,400, diffeo $$\lambda$$ = 0.03 at step 2,890) follow the same pattern as
the seed-1 blow-ups: the gradient norm stays near 0.005–0.05 for most of training, then jumps far
past the clipping threshold of 1.0 (to 86 and 355 in the two seed-1 runs). Clipping rescales the
gradient, but Adam's per-parameter normalisation still takes an oversized step. Every kept
checkpoint predates its spike.*
