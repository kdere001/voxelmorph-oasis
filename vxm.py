"""VoxelMorph on OASIS: the model code used by run.py.

Copied from voxelmorph_oasis.ipynb without changes (data loading, warp, losses, U-Net,
metrics), so the tutorial and the experiments run the same code. test_vxm.py checks that
the two stay identical.
"""
import csv, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = (torch.device("mps") if torch.backends.mps.is_available()
          else torch.device("cuda") if torch.cuda.is_available()
          else torch.device("cpu"))

# ---- data (notebook section 2) ----

def _resize(x, shape, nearest):
    if tuple(x.shape[2:]) == tuple(shape):
        return x
    if nearest:
        return F.interpolate(x, size=tuple(shape), mode="nearest")
    return F.interpolate(x, size=tuple(shape), mode="trilinear", align_corners=True)


def load_subject(sid, cfg):
    """One subject at the target resolution, from its .npz (built from raw if missing)."""
    cache = Path(cfg["cache_dir"]) / f"OASIS_{sid}_{'x'.join(map(str, cfg['shape']))}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: torch.from_numpy(z[k]) for k in ("img", "lab", "mask")}

    import nibabel as nib
    d, name = Path(cfg["data_dir"]), f"OASIS_{sid}_0000.nii.gz"
    if not (d / "imagesTr" / name).exists():
        raise FileNotFoundError(f"{d / 'imagesTr' / name} not found. Download the data first: "
                                "see the Data section of the README.")
    img = torch.from_numpy(nib.load(d / "imagesTr" / name).get_fdata().astype(np.float32))[None, None]
    lab = torch.from_numpy(nib.load(d / "labelsTr" / name).get_fdata().astype(np.float32))[None, None]
    mp = d / "masksTr" / name
    mask = (torch.from_numpy(nib.load(mp).get_fdata().astype(np.float32))[None, None]
            if mp.exists() else (img > 0).float())

    img  = _resize(img,  cfg["shape"], nearest=False)
    lab  = _resize(lab,  cfg["shape"], nearest=True)   # never interpolate a label map
    mask = _resize(mask, cfg["shape"], nearest=True)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)   # per volume to [0, 1]

    out = {"img": img[0], "lab": lab[0], "mask": mask[0]}       # each (1, *shape)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{k: v.numpy() for k, v in out.items()})
    return out


# ---- spatial transformer (section 3) ----

ALIGN_CORNERS = True   # used by identity_grid AND every grid_sample call

def identity_grid(shape, device=None, dtype=torch.float32):
    """(1, *shape, ndims), last axis ordered (x, y, z) <-> (W, H, D)."""
    vecs = [torch.linspace(-1.0, 1.0, s, device=device, dtype=dtype) for s in shape]
    grids = torch.meshgrid(*vecs, indexing="ij")   # each (D, H, W), tensor-dim order
    return torch.stack(grids[::-1], dim=-1).unsqueeze(0)   # reverse -> (x, y, z)


def warp(volume, u, mode="bilinear"):
    """Warp `volume` by displacement `u` in voxel units.

    volume : (N, C, *shape)
    u      : (N, ndims, *shape), channel d = displacement along tensor dim d
    mode   : "bilinear" for images, "nearest" for label maps
    """
    shape = volume.shape[2:]
    # voxels -> normalised: for align_corners=True, one voxel is 2/(size-1)
    scale = torch.tensor([2.0 / max(s - 1, 1) for s in shape],
                         device=u.device, dtype=u.dtype)
    delta = u * scale.view(1, -1, *([1] * len(shape)))
    delta = delta.movedim(1, -1).flip(-1)          # -> (N, *shape, ndims), (x, y, z)
    grid = identity_grid(shape, volume.device, delta.dtype) + delta
    return F.grid_sample(volume, grid, mode=mode, padding_mode="border",
                         align_corners=ALIGN_CORNERS)


# ---- losses (section 4) ----

def mse(m_hat, f):
    return torch.mean((f - m_hat) ** 2)

def smoothness(u):
    """Mean squared first differences of the displacement, over all spatial axes."""
    total = u.new_zeros(())
    for d in range(2, u.ndim):
        total = total + (u.diff(dim=d) ** 2).mean()
    return total / (u.ndim - 2)


# ---- U-Net (section 5) ----

def conv_block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, stride=stride, padding=1),
                         nn.LeakyReLU(0.2))

class UNet(nn.Module):
    def __init__(self, enc=(16, 32, 32, 32), dec=(32, 32, 32, 32), final=(16, 16)):
        super().__init__()
        self.encoders = nn.ModuleList()
        cin = 2                                    # moving and fixed, concatenated
        for i, c in enumerate(enc):
            self.encoders.append(conv_block(cin, c, stride=1 if i == 0 else 2))
            cin = c
        self.n_up = len(enc) - 1
        self.decoders = nn.ModuleList()
        for i, c in enumerate(dec):
            skip = enc[self.n_up - 1 - i] if i < self.n_up else 0
            self.decoders.append(conv_block(cin + skip, c))
            cin = c
        self.refine = nn.ModuleList(
            [conv_block(a, b) for a, b in zip((cin, *final), final)])
        self.head = nn.Conv3d(final[-1], 3, 3, padding=1)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-5)   # start at identity
        nn.init.zeros_(self.head.bias)

    def forward(self, moving, fixed):
        x = torch.cat([moving, fixed], dim=1)
        skips = []
        for e in self.encoders:
            x = e(x); skips.append(x)
        for i, d in enumerate(self.decoders):
            if i < self.n_up:
                s = skips[self.n_up - 1 - i]
                x = F.interpolate(x, size=s.shape[2:], mode="nearest")
                x = torch.cat([x, s], dim=1)
            x = d(x)
        for r in self.refine:
            x = r(x)
        return self.head(x)          # displacement, in voxel units


# ---- metrics (section 6) ----

CLAMP_MIN = 1e-6   # floor on det J before the log; folding % is reported separately

def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

def dice(pred_labels, true_labels, label_ids):
    """Mean Dice over structures present in either volume, plus the per-label dict."""
    a, b = _np(pred_labels).astype(np.int32).ravel(), _np(true_labels).astype(np.int32).ravel()
    per = {}
    for lid in label_ids:
        if lid == 0:
            continue
        ma, mb = a == lid, b == lid
        n = int(ma.sum()) + int(mb.sum())
        if n:                       # absent from both -> skip, do not score zero
            per[int(lid)] = 2.0 * float((ma & mb).sum()) / n
    return (float(np.mean(list(per.values()))) if per else float("nan")), per

def jacobian_determinant(u):
    """det(I + grad u) by central differences, in voxel units. u: (1,3,*shape) or (3,*shape)."""
    u = _np(u)
    if u.ndim == 5:
        u = u[0]
    g = [np.gradient(u[i], axis=(0, 1, 2)) for i in range(3)]
    J = np.empty((3, 3, *u.shape[1:]))
    for i in range(3):
        for j in range(3):
            J[i, j] = g[i][j] + (1.0 if i == j else 0.0)
    return (J[0,0]*(J[1,1]*J[2,2] - J[1,2]*J[2,1])
          - J[0,1]*(J[1,0]*J[2,2] - J[1,2]*J[2,0])
          + J[0,2]*(J[1,0]*J[2,1] - J[1,1]*J[2,0]))

def folding_fraction(det_j, mask=None):
    d = _np(det_j)
    if mask is not None:
        d = d[_np(mask).astype(bool).reshape(d.shape)]
    return float(np.mean(d <= 0.0))

def sdlogj(det_j, mask=None):
    d = _np(det_j)
    if mask is not None:
        d = d[_np(mask).astype(bool).reshape(d.shape)]
    return float(np.std(np.log(np.clip(d, CLAMP_MIN, None))))


# ---- diffeomorphic extension (not in the notebook) ----
#
# Dalca et al. 2019: the network outputs a stationary velocity field v, and the
# displacement is its exponential, phi = exp(v), found by scaling and squaring:
# start from v / 2^K, a small step that is almost certainly invertible, then compose the
# map with itself K times. A composition of invertible maps is invertible, so phi folds
# only through discretisation error. The smoothness loss goes on v, as in VoxelMorph.

INT_STEPS = 7   # VoxelMorph's default

def compose(a, b):
    """Displacement of x -> x + b(x) + a(x + b(x)): apply b, then a."""
    return b + warp(a, b)

def integrate(v, steps=INT_STEPS):
    """exp(v) by scaling and squaring. v and the result: (N, ndims, *shape), voxel units."""
    u = v / 2 ** steps
    for _ in range(steps):
        u = compose(u, u)
    return u

def displacement(model, moving, fixed, diffeo):
    """(u, r): the displacement used to warp, and the field the smoothness loss sees."""
    out = model(moving, fixed)
    return (integrate(out), out) if diffeo else (out, out)


# ---- full-resolution evaluation, Learn2Reg protocol (not in the notebook) ----
#
# The network sees half-resolution images; everything is scored at 1 mm on the original
# labels, the way Learn2Reg's evaluation code does it (github.com/MDL-UzL/L2R,
# evaluation/evaluation.py and utils.py, read Dec 8 2026). Differences from that code are
# marked "differs".

from scipy import ndimage

L2R_LABELS = list(range(1, 36))
# The 19 official Learn2Reg validation pairs: fixed OASIS_0395..0413, moving the next one.
L2R_VAL_PAIRS = [(f"{i:04d}", f"{i + 1:04d}") for i in range(395, 414)]


def load_full(sid, data_dir="data/OASIS"):
    """Labels and mask of one subject at 1 mm, as integer numpy arrays (160, 224, 192)."""
    import nibabel as nib
    d, name = Path(data_dir), f"OASIS_{sid}_0000.nii.gz"
    lab = np.rint(nib.load(d / "labelsTr" / name).get_fdata()).astype(np.int16)
    mask = nib.load(d / "masksTr" / name).get_fdata() > 0
    return lab, mask


def upsample_field(u, full_shape):
    """Half-res displacement (1, 3, *half) in half-res voxels -> (3, *full) in 1 mm voxels.

    The half-res images were made by trilinear resizing with align_corners=True, so half-res
    voxel i sits at full-res coordinate i * (N_full - 1) / (N_half - 1) on each axis. The
    field is resized the same way and each component is multiplied by that axis's factor
    (2.013, 2.009, 2.011 here, not exactly 2).
    """
    half = u.shape[2:]
    scale = torch.tensor([(f - 1) / (h - 1) for f, h in zip(full_shape, half)],
                         dtype=u.dtype, device=u.device).view(1, 3, 1, 1, 1)
    up = F.interpolate(u, size=tuple(full_shape), mode="trilinear", align_corners=True) * scale
    return up[0].detach().cpu().numpy().astype(np.float32)


def l2r_warp_labels(moving_lab, disp):
    """Learn2Reg: map_coordinates(moving, identity + disp, order=0), voxel units, channel d
    moving along array axis d (the same convention as warp() above)."""
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in moving_lab.shape], indexing="ij"))
    return ndimage.map_coordinates(moving_lab, grid + disp, order=0)


def l2r_dice(fixed, moving, warped, labels=L2R_LABELS):
    """Learn2Reg: per label; NaN (left out of the mean) if the label is absent from the fixed
    or the moving segmentation."""
    out = []
    for i in labels:
        f, m = fixed == i, moving == i
        if not f.any() or not m.any():
            out.append(np.nan); continue
        w = warped == i
        s = f.sum() + w.sum()
        out.append(2.0 * (f & w).sum() / s if s else 0.0)
    return float(np.nanmean(out)), out


def _hd95_one(a, b):
    """95th-percentile symmetric surface distance between two boolean masks, in voxels.

    Differs: Learn2Reg uses DeepMind's surface-distance package, which weights each surface
    element by its area; this takes the plain percentile over surface voxels. Computed in
    the bounding box of both masks (plus a margin) so it stays fast.
    """
    if not a.any() or not b.any():
        return float("inf")                     # as in Learn2Reg: an empty label gives inf
    idx = np.argwhere(a | b)
    lo, hi = np.maximum(idx.min(0) - 2, 0), idx.max(0) + 3
    a, b = a[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], b[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    sa = a & ~ndimage.binary_erosion(a)
    sb = b & ~ndimage.binary_erosion(b)
    d_ab = ndimage.distance_transform_edt(~sb)[sa]
    d_ba = ndimage.distance_transform_edt(~sa)[sb]
    return float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))


def l2r_hd95(fixed, moving, warped, labels=L2R_LABELS):
    out = []
    for i in labels:
        if not (fixed == i).any() or not (moving == i).any():
            out.append(np.nan); continue
        out.append(_hd95_one(fixed == i, warped == i))
    return float(np.nanmean(out)), out


def l2r_sdlogj(disp):
    """Learn2Reg's SDlogJ exactly as their code computes it: central differences with zero
    padding, 2 voxels cropped from every border, std of log(det J + 3) clipped to
    [1e-9, 1e9], no mask. The +3 is in their code; it makes the number smaller than the
    usual std(log det J), so it is only comparable with other Learn2Reg numbers."""
    k = np.array([-0.5, 0.0, 0.5])
    grads = np.empty((3, 3, *disp.shape[1:]), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            shape = [1, 1, 1]; shape[j] = 3
            grads[i, j] = ndimage.correlate(disp[i], k.reshape(shape), mode="constant", cval=0.0)
    J = grads + np.eye(3, dtype=np.float32).reshape(3, 3, 1, 1, 1)
    J = J[:, :, 2:-2, 2:-2, 2:-2]
    det = (J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
           - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
           + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))
    return float(np.log(np.clip(det + 3, 1e-9, 1e9)).std())


def score_pair(disp, fixed_lab, moving_lab, fixed_mask):
    """Every metric for one pair, given a full-resolution field (3, *full) in voxels."""
    warped = l2r_warp_labels(moving_lab, disp)
    dsc, dsc_per = l2r_dice(fixed_lab, moving_lab, warped)
    hd, _ = l2r_hd95(fixed_lab, moving_lab, warped)
    det = jacobian_determinant(disp)              # notebook's det J, for folding and SDlogJ
    return {"dice": dsc, "hd95": hd, "sdlogj_l2r": l2r_sdlogj(disp),
            "sdlogj": sdlogj(det, fixed_mask), "folding_pct": 100 * folding_fraction(det, fixed_mask),
            "dice_per_label": dsc_per}
