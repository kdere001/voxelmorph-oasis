"""Tests for vxm.py. Fast, CPU only, no data needed:  pytest test_vxm.py"""
import ast, json
from pathlib import Path

import numpy as np
import pytest
import torch

import vxm

torch.manual_seed(0)


# ---- the tutorial notebook and vxm.py run the same code ----

SHARED = ["_resize", "load_subject", "identity_grid", "warp", "mse", "smoothness",
          "conv_block", "UNet", "_np", "dice", "jacobian_determinant", "folding_fraction",
          "sdlogj"]


def _definitions(source):
    """name -> AST dump of every top-level function and class (comments ignored)."""
    return {n.name: ast.dump(n) for n in ast.parse(source).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def _notebook_source():
    nb = json.loads(Path(__file__).with_name("voxelmorph_oasis.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    # Drop notebook-only lines (shell and magics) so the cells parse as Python.
    return "\n".join(l for c in cells for l in c.splitlines() if not l.lstrip().startswith(("!", "%")))


@pytest.mark.parametrize("name", SHARED)
def test_notebook_and_module_identical(name):
    nb, mod = _definitions(_notebook_source()), _definitions(Path(vxm.__file__).read_text())
    assert name in nb and name in mod
    assert nb[name] == mod[name], f"{name} differs between voxelmorph_oasis.ipynb and vxm.py"


# ---- spatial transformer and diffeomorphic integration ----

SHAPE = (12, 14, 10)


def _linear_image():
    """An image that is linear in the coordinates, so trilinear resampling is exact."""
    g = torch.stack(torch.meshgrid(*[torch.arange(s, dtype=torch.float32) for s in SHAPE],
                                   indexing="ij"))
    return (0.3 * g[0] + 0.5 * g[1] + 0.7 * g[2])[None, None]


def _smooth_field(scale):
    """A smooth random field (1, 3, *SHAPE) in voxels, zero at the border."""
    u = torch.nn.functional.avg_pool3d(torch.randn(1, 3, *SHAPE), 5, 1, 2)
    u[..., :2, :, :] = u[..., -2:, :, :] = 0
    u[..., :2, :] = u[..., -2:, :] = 0
    u[..., :2] = u[..., -2:] = 0
    return scale * u / u.abs().max()


def test_zero_field_leaves_image_unchanged():
    img = torch.rand(1, 1, *SHAPE)
    assert torch.allclose(vxm.warp(img, torch.zeros(1, 3, *SHAPE)), img, atol=1e-5)


def test_warp_samples_at_x_plus_u():
    """A constant shift of one voxel along each axis moves a linear image by its slope."""
    img = _linear_image()
    for axis, slope in enumerate((0.3, 0.5, 0.7)):
        u = torch.zeros(1, 3, *SHAPE); u[:, axis] = 1.0
        inner = (slice(None), slice(None), slice(1, -2), slice(1, -2), slice(1, -2))
        assert torch.allclose(vxm.warp(img, u)[inner], img[inner] + slope, atol=1e-4)


def test_compose_applies_b_then_a():
    """compose(a, b) is the displacement of x -> x + b(x) + a(x + b(x)): warping by it equals
    warping by a and then by b (exact for a linear image)."""
    img = _linear_image()
    a, b = _smooth_field(1.0), _smooth_field(1.0)
    once = vxm.warp(img, vxm.compose(a, b))
    twice = vxm.warp(vxm.warp(img, a), b)
    inner = (slice(None), slice(None), slice(3, -3), slice(3, -3), slice(3, -3))
    assert torch.allclose(once[inner], twice[inner], atol=1e-3)


def test_integrate_zero_velocity_is_identity():
    assert torch.equal(vxm.integrate(torch.zeros(1, 3, *SHAPE)), torch.zeros(1, 3, *SHAPE))


def test_integrated_field_does_not_fold():
    """A velocity large enough to fold when used directly as a displacement gives a
    positive Jacobian determinant everywhere once integrated."""
    v = _smooth_field(4.0)
    assert vxm.folding_fraction(vxm.jacobian_determinant(v)) > 0          # plain folds
    assert vxm.folding_fraction(vxm.jacobian_determinant(vxm.integrate(v))) == 0


# ---- full-resolution evaluation ----

def test_upsample_field_scales_voxel_units():
    """A constant half-res shift of 1 voxel is (N_full - 1) / (N_half - 1) full-res voxels."""
    half, full = (5, 6, 7), (9, 11, 13)
    up = vxm.upsample_field(torch.ones(1, 3, *half), full)
    for d in range(3):
        assert np.allclose(up[d], (full[d] - 1) / (half[d] - 1))


def test_dice_identical_and_missing_labels():
    lab = np.random.default_rng(0).integers(0, 4, size=(10, 10, 10))
    score, per = vxm.l2r_dice(lab, lab, lab, labels=[1, 2, 3, 9])
    assert score == 1.0 and np.isnan(per[3])          # label 9 absent: left out of the mean


def test_identity_field_scores():
    lab = np.zeros((20, 20, 20), np.int16); lab[5:15, 5:15, 5:15] = 1
    r = vxm.score_pair(np.zeros((3, 20, 20, 20), np.float32), lab, lab, lab > 0)
    assert r["dice"] == 1.0 and r["folding_pct"] == 0.0 and r["hd95"] == 0.0


# ---- Demons baseline: its field follows the same convention as warp() ----

def test_demons_field_convention():
    sitk = pytest.importorskip("SimpleITK")
    import demons
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in (24, 28, 20)], indexing="ij"))
    blob = lambda c: np.exp(-((g - np.array(c).reshape(3, 1, 1, 1)) ** 2).sum(0) / 0.15)
    fixed = blob((0.0, 0.0, 0.0)).astype(np.float32)
    moving = blob((0.15, -0.1, 0.05)).astype(np.float32)
    u = demons.demons(moving, fixed, sigma=1.0, iters=50)
    m, f = torch.from_numpy(moving)[None, None], torch.from_numpy(fixed)[None, None]
    before, after = vxm.mse(m, f).item(), vxm.mse(vxm.warp(m, u), f).item()
    assert after < 0.5 * before                       # registers with our warp ...
    assert vxm.mse(vxm.warp(m, u.flip(1)), f).item() > after   # ... and not with axes swapped
