# Unsupervised deformable and diffeomorphic registration of brain MRI

Registration means finding the deformation that maps one brain scan onto another, so the same
structures line up. This project trains a small neural network to do it in a fraction of a
second, learning only from the images, never from labels.

<p align="center"><img src="docs/figures/registration_loop.gif" width="640"
alt="A moving brain scan laid over a fixed one and deformed until its structures line up"></p>

**Full write-up:** [kdere001.github.io/voxelmorph-oasis](https://kdere001.github.io/voxelmorph-oasis/)

## In short

- **What:** a from-scratch PyTorch reimplementation of VoxelMorph and its diffeomorphic variant,
  on 414 OASIS brain MRIs from the Learn2Reg 2021 challenge (Task 3).
- **Model:** U-Net, 272k parameters. Loss: image MSE after warping + λ · smoothness. The
  diffeomorphic version outputs a velocity field and integrates it by scaling and squaring
  (7 steps), so the map is invertible by construction.
- **Protocol:** split by subject before training; trained at half resolution (80×112×96) and
  scored at 1 mm on the 19 official validation pairs with the challenge's metrics. Labels are
  used only for scoring.
- **Baseline:** diffeomorphic Demons (SimpleITK), tuned on separate selection pairs.

## Results

| method | Dice | worst pair | HD95 (mm) | folded voxels | s / pair |
| --- | --- | --- | --- | --- | --- |
| no registration | 0.572 ± 0.052 | 0.452 | 4.09 | - | - |
| Demons, tuned | 0.719 ± 0.078 | 0.529 | 3.03 | 0 | 6.1, CPU |
| plain, λ = 0.03 | 0.721 ± 0.048 | 0.615 | 2.84 | 0.45 % | 0.28, GPU |
| **diffeomorphic, λ = 0.1** | **0.720 ± 0.035** | **0.657** | **2.83** | **0** | 0.34, GPU |
| VoxelMorph-huge, full res. (published) | 0.847 ± 0.014 | | 1.55 | | |

The diffeomorphic network matches the best plain network with zero folding, and both match
tuned Demons with a better worst case. A second training seed gives 0.717 for both; seed-to-seed
differences (~0.008) exceed the plain-diffeo gap, so the claim is equal accuracy without folding.
On the same 4 CPU threads a network takes ~4 s, so the speed-up is mostly the GPU.

## Repo

| file | what it is |
| --- | --- |
| [`vxm.py`](vxm.py) | model, warping, diffeomorphic integration, Learn2Reg metrics |
| [`run.py`](run.py), [`train.sh`](train.sh) | experiment list, resumable training, evaluation |
| [`demons.py`](demons.py) | classical baseline: tuning, scoring, CPU timing |
| [`results.ipynb`](results.ipynb) | every table and figure of the write-up |
| `results/half/` | per run: `best.pt` (1 MB), training history, config; per-pair scores in `eval/` |
| [`voxelmorph_oasis.ipynb`](voxelmorph_oasis.ipynb) | tutorial notebook, quarter resolution (midterm) |
| `results/` (top level) | midterm runs at quarter resolution, used by the tutorial notebook |
| [`test_vxm.py`](test_vxm.py) | 22 tests, no data needed |
| `docs/`, `animation/` | the write-up, figures and animations |

## Reproduce

```bash
pip install -r requirements.txt
pytest test_vxm.py          # seconds, no data
python run.py eval          # rescore all saved models, then run results.ipynb (~20 min)
./train.sh plain            # also: diffeo, seeds (~2.4 h per run on an M2, 22 h for all nine)
```

**Data.** Not redistributed (OASIS Data Use Agreement). Download the OASIS set from the
**L2R-Dataset (pre-2022)** table on the [Learn2Reg datasets page](https://learn2reg.grand-challenge.org/Datasets/)
and unzip it into `data/`; downsampled copies are made on first use. Data were provided by OASIS
(Marcus et al., 2007, [doi:10.1162/jocn.2007.19.9.1498](https://doi.org/10.1162/jocn.2007.19.9.1498)).
