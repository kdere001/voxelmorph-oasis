# Sanity report

11/11 checks passed

- **PASS** - zero displacement returns the input - float64: 1.78e-15, float32: 1.31e-06
- **PASS** - constant integer shift equals torch.roll - max |err| 2.22e-15
- **PASS** - per-axis shift moves the correct axis - all 3 axes correct
- **PASS** - nearest label warp invents no new values - 6 of 6 labels survive
- **PASS** - det J = 1 for the identity transform - max |det J - 1| = 0.00e+00
- **PASS** - det J = s^3 for uniform scaling (s=0.5) - max |det J - 0.125| = 0.00e+00
- **PASS** - Dice matches a hand-computed overlap - got 0.500000, expected 0.5
- **PASS** - model starts at the identity transform - max |u| at init = 8.30e-06 voxels
- **PASS** - the split is by subject, not by pair - 32 train / 8 val subjects, 992 training pairs, no validation subject in any of them
- **PASS** - register to self keeps u at zero and Dice at 1 - mean |u| = 0.0000 voxels (< 0.5), Dice = 1.0000 (> 0.99)
- **PASS** - overfitting a single pair drives similarity down - MSE 0.00648 -> 0.00079 (12.1% of the floor, target < 25%)
