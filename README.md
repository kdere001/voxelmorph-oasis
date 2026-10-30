# Unsupervised deformable registration of brain MRI

A from-scratch PyTorch reimplementation of [VoxelMorph](https://arxiv.org/abs/1809.05231),
trained on OASIS brain MRI from the Learn2Reg 2021 task. A small U-Net takes two scans and
outputs a displacement field that aligns one to the other. The experiment measures how the
smoothness weight λ trades accuracy against plausible deformations.

**Segmentation labels are never in the loss.** The loss is image similarity after warping
plus a smoothness penalty, so the labels give an independent check through Dice.

Everything is in one notebook, [`voxelmorph_oasis.ipynb`](voxelmorph_oasis.ipynb): data,
warp, U-Net, losses, metrics, 11 correctness checks, baselines, training, the λ sweep and
the figures.

## Running it

To just see the results, open the notebook on GitHub: its figures and tables are saved in it.
Running it needs the data below, which is not in this repo.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyterlab
jupyter lab voxelmorph_oasis.ipynb
```

| `RETRAIN` | what runs | time |
| --- | --- | --- |
| `False` (default) | loads the weights and scores in `results/`, redraws the figures | about 4 min on an M2 |
| `True` | retrains all five λ and rescores them, overwriting `results/` | about 90 min on an M2 |

## Results

56 validation pairs, one training run per λ.

| method | mean Dice | gain | pairs improved | folding % | SDlogJ |
| --- | --- | --- | --- | --- | --- |
| identity (floor) | 0.5801 ± 0.0630 | - | - | 0.000 | 0.0000 |
| affine (per pair) | 0.5770 ± 0.0630 | -0.0031 | 15/56 | 0.000 | 0.0000 |
| model, lambda = 0.01 | 0.5568 ± 0.0514 | -0.0233 | 22/56 | 1.008 | 1.3874 |
| model, lambda = 0.1 | 0.6040 ± 0.0439 | +0.0239 | 42/56 | 0.024 | 0.3278 |
| model, lambda = 0.5 | 0.6045 ± 0.0448 | +0.0244 | 49/56 | 0.000 | 0.1254 |
| model, lambda = 2 | 0.5870 ± 0.0567 | +0.0070 | 53/56 | 0.000 | 0.0445 |
| model, lambda = 8 | 0.5804 ± 0.0626 | +0.0003 | 21/56 | 0.000 | 0.0135 |

## Not done yet

- Half resolution (80×112×96) on all 414 subjects
- LNCC instead of MSE
- The diffeomorphic variant
- A comparison against published VoxelMorph
- Repeats over several seeds

## Data

The scans are not in this repo because the OASIS Data Use Agreement restricts sharing them.
By downloading them you agree to the
[agreement](https://sites.wustl.edu/oasisbrains/home/access).

1. On the [Learn2Reg datasets page](https://learn2reg.grand-challenge.org/Datasets/), scroll
   to the **L2R-Dataset (pre-2022)** table and use the download link in its **OASIS** column
   (1.3 GB). Do not use the OASIS section higher up the page: it links to a different site.
2. Extract it into `data/` (`unzip OASIS.zip -d data/`), so that the scans are in these folders:

   ```
   data/OASIS/imagesTr/OASIS_0001_0000.nii.gz
   data/OASIS/labelsTr/OASIS_0001_0000.nii.gz
   data/OASIS/masksTr/OASIS_0001_0000.nii.gz
   ```

3. Run the notebook. There is no separate preprocessing step: the first run downsamples the
   40 subjects it uses (32 train, 8 validation) to 40×56×48 at 4 mm and saves them to
   `data/quarter/`, which took a few seconds on an M2. Later runs reuse those files.

Source: [Learn2Reg 2021, Task 3](https://learn2reg.grand-challenge.org/Learn2Reg2021/),
prepared by Hoopes and Dalca for [HyperMorph](https://arxiv.org/abs/2101.01035) from
[OASIS](https://sites.wustl.edu/oasisbrains/).

Data were provided by OASIS. OASIS-1: Cross-Sectional: Principal Investigators: D. Marcus,
R. Buckner, J. Csernansky, J. Morris; P50 AG05681, P01 AG03991, P01 AG026276, R01 AG021910,
P20 MH071616, U24 RR021382. Citation: Marcus et al., 2007,
[doi:10.1162/jocn.2007.19.9.1498](https://doi.org/10.1162/jocn.2007.19.9.1498).
