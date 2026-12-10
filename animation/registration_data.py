"""Frames for animation/registration_loop.py: one real registration, sampled along the flow.

The diffeomorphic network (diffeo_lam0.1) gives a velocity field v; phi_a = exp(a * v) for a in
[0, 1] is a genuine partial deformation, so every frame is a real intermediate map, not a
crossfade. For each a we sample one coronal slice of the warped moving image and of four
smoothed structure masks (outlined at 0.5), at 1 mm, and cache them.

    python -m animation.registration_data        # from the repo root; writes animation/cache/
The cache holds OASIS-derived slices: keep it local (gitignored).
"""
import pickle
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from skimage import measure

import run
import vxm

FIXED, MOVING, K = "0401", "0402", 112          # pair (fixed <- moving) and coronal index (axis 1)
N = 121                                          # samples of a in [0, 1] (>= frames of the 3 s deformation at 30 fps)
ZOOM = 5                                         # display upsampling of the image
STRUCT = {"lateral ventricles": [3, 22], "hippocampus": [14, 30], "thalamus": [7, 26], "putamen": [9, 28]}
FULL = (160, 224, 192)
OUT = Path("animation/cache/registration.pkl")


def image(sid):
    a = nib.load(Path(run.CONFIG["data_dir"]) / "imagesTr" / f"OASIS_{sid}_0000.nii.gz").get_fdata()
    return ((a - a.min()) / (a.max() - a.min())).astype(np.float32)


def soft_masks(lab):
    return {n: ndimage.gaussian_filter(np.isin(lab, ids).astype(np.float32), 0.6) for n, ids in STRUCT.items()}


def contours(sl):
    """Closed outlines of a 2D soft mask, in slice-index coordinates (x, z)."""
    return [c for c in measure.find_contours(sl, 0.5) if len(c) > 8]


def main():
    cfg = run.CONFIG
    model = vxm.UNet().to(vxm.DEVICE)
    model.load_state_dict(torch.load("results/half/diffeo_lam0.1/best.pt", map_location=vxm.DEVICE))
    model.eval()
    half = lambda s: vxm.load_subject(s, cfg)["img"][None].to(vxm.DEVICE)
    with torch.no_grad():
        v = model(half(MOVING), half(FIXED))

    F, M = image(FIXED), image(MOVING)
    flab, fmask = vxm.load_full(FIXED, cfg["data_dir"])
    mlab, mmask = vxm.load_full(MOVING, cfg["data_dir"])
    fsoft, msoft = soft_masks(flab), soft_masks(mlab)

    # crop: union of both brain masks on this slice, plus a margin
    m = fmask[:, K, :] | mmask[:, K, :]
    xs, zs = np.where(m)
    x0, x1 = max(xs.min() - 6, 0), min(xs.max() + 7, FULL[0])
    z0, z1 = max(zs.min() - 6, 0), min(zs.max() + 7, FULL[2])

    grid = np.stack(np.meshgrid(np.arange(FULL[0]), [K], np.arange(FULL[2]), indexing="ij"))[:, :, 0, :]
    up = lambda a: ndimage.zoom(a[x0:x1, z0:z1], ZOOM, order=3)
    to_u8 = lambda a: (np.clip(a, 0, 1) * 255).astype(np.uint8)

    frames = []
    for a in np.linspace(0, 1, N):
        with torch.no_grad():
            u = vxm.integrate(a * v)
        U = vxm.upsample_field(u, FULL)[:, :, K, :]                  # (3, 160, 192) on the fixed slice
        coords = grid + U
        img = ndimage.map_coordinates(M, coords, order=1)
        outl = {n: contours(ndimage.map_coordinates(s, coords, order=1)) for n, s in msoft.items()}
        frames.append({"a": float(a), "img": to_u8(up(img)), "outlines": outl})
        print(f"a = {a:.3f}", end="\r")

    def slice_dice(warped_lab):
        ds = []
        for ids in STRUCT.values():
            A, B = np.isin(flab[:, K, :], ids), np.isin(warped_lab, ids)
            ds.append(2 * (A & B).sum() / (A.sum() + B.sum()))
        return float(np.mean(ds))

    U1 = vxm.upsample_field(vxm.integrate(v).detach(), FULL)
    warped_lab = vxm.l2r_warp_labels(mlab, U1)[:, K, :]
    data = {"pair": (FIXED, MOVING), "slice": K, "crop": (x0, x1, z0, z1), "zoom": ZOOM,
            "structures": list(STRUCT), "frames": frames,
            "fixed_img": to_u8(up(F[:, K, :])),
            "fixed_outlines": {n: contours(s[:, K, :]) for n, s in fsoft.items()},
            "dice": (slice_dice(mlab[:, K, :]), slice_dice(warped_lab))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(data, open(OUT, "wb"))
    print(f"\nwrote {OUT}: {N} frames, crop {x1 - x0}x{z1 - z0}, slice Dice {data['dice'][0]:.2f} -> {data['dice'][1]:.2f}")


if __name__ == "__main__":
    main()
