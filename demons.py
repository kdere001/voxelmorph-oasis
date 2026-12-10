"""Classical baseline: SimpleITK diffeomorphic Demons, scored like the networks.

Demons registers the same half-resolution images the networks see. Its field is upsampled
to 1 mm with vxm.upsample_field and scored with vxm.score_pair, exactly as in run.py's
evaluate(), so the only difference from the networks is the method that makes the field.

Runtime is compared on the same resources: Demons runs on the CPU with THREADS threads, and
`python demons.py cputime` times the networks on the CPU with the same number of threads
(their GPU times are in results/half/eval/*.csv).

    python demons.py tune      # pick the field smoothing on selection pairs (0385-0394)
    python demons.py report    # score the chosen setting on the 19 official pairs
    python demons.py cputime   # network inference on the CPU, THREADS threads
"""
import csv, json, os, sys, time
from pathlib import Path

THREADS = 4   # set before torch is imported, so torch uses the same number
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import numpy as np
import SimpleITK as sitk
import torch

import vxm
from run import CONFIG, EXPERIMENTS

sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(THREADS)
torch.set_num_threads(THREADS)

FULL = (160, 224, 192)
OUT = Path(CONFIG["out_dir"]) / "demons"
# Tuning pairs follow the official convention (fixed i, moving i + 1) on the selection
# subjects, which the report pairs never overlap.
TUNE_PAIRS = [(f"{i:04d}", f"{i + 1:04d}") for i in range(385, 394)]
# Dice fell from sigma 1.0 to 2.0 in a first pass, so the grid reaches below 1.
TUNE_GRID = ([dict(sigma=s, iters=100) for s in (0.5, 0.75, 1.0, 1.5, 2.0)]
             + [dict(sigma=s, iters=200) for s in (0.5, 0.75, 1.0)])


def machine():
    return {"threads": THREADS, "cpu": os.uname().machine, "load_avg_1_5_15": os.getloadavg()}


def half_image(sid):
    return vxm.load_subject(sid, CONFIG)["img"][0].numpy()   # (80, 112, 96), in [0, 1]


def demons(moving, fixed, sigma, iters):
    """Displacement (1, 3, *half) in half-res voxels, channel d along array axis d, such
    that warped(x) = moving(x + u(x)): the convention of vxm.warp."""
    f = sitk.DiffeomorphicDemonsRegistrationFilter()
    f.SetNumberOfIterations(iters)
    f.SetStandardDeviations(sigma)
    f.SetMaximumRMSError(0.0)              # always run all iterations, so time is comparable
    f.SetNumberOfThreads(THREADS)
    field = f.Execute(sitk.GetImageFromArray(fixed), sitk.GetImageFromArray(moving))
    a = sitk.GetArrayFromImage(field)      # (80, 112, 96, 3), components in x, y, z order
    u = np.ascontiguousarray(a[..., ::-1].transpose(3, 0, 1, 2))  # x,y,z = axes 2,1,0
    return torch.from_numpy(u)[None].float()


def register(img, moving, fixed, p):
    """Registration time as run.py measures it: field + upsampling to 1 mm."""
    t = time.perf_counter()
    disp = vxm.upsample_field(demons(img[moving], img[fixed], p["sigma"], p["iters"]), FULL)
    return disp, time.perf_counter() - t


def full_image(sid):
    """1 mm image scaled to [0, 1], as in results.ipynb."""
    import nibabel as nib
    a = nib.load(Path(CONFIG["data_dir"]) / "imagesTr" / f"OASIS_{sid}_0000.nii.gz").get_fdata()
    a = a.astype(np.float32)
    return (a - a.min()) / (a.max() - a.min())


def image_mse(moving, fixed, disp, mask):
    """MSE between fixed and warped moving at 1 mm inside the fixed brain mask, as in the
    image MSE column of results.ipynb (computed here because Demons has no saved weights)."""
    w = vxm.warp(torch.from_numpy(moving)[None, None], torch.from_numpy(disp)[None])
    return float(((w[0, 0].numpy() - fixed)[mask] ** 2).mean())


def tune():
    OUT.mkdir(parents=True, exist_ok=True)
    subj = sorted({s for p in TUNE_PAIRS for s in p})
    img = {s: half_image(s) for s in subj}
    lab = {s: vxm.load_full(s, CONFIG["data_dir"])[0] for s in subj}
    rows, start = [], time.perf_counter()
    for p in TUNE_GRID:
        d, secs = [], []
        for fixed, moving in TUNE_PAIRS:
            disp, s = register(img, moving, fixed, p)
            warped = vxm.l2r_warp_labels(lab[moving], disp)
            d.append(vxm.l2r_dice(lab[fixed], lab[moving], warped)[0]); secs.append(s)
        rows.append({**p, "dice": float(np.mean(d)), "seconds_median": float(np.median(secs))})
        print(f"sigma {p['sigma']:<4} iters {p['iters']}  Dice {rows[-1]['dice']:.4f}  "
              f"{rows[-1]['seconds_median']:.1f} s/pair", flush=True)
    best = max(rows, key=lambda r: r["dice"])
    (OUT / "tune.json").write_text(json.dumps({
        "pairs": TUNE_PAIRS, "selected_by": "mean 1 mm Dice on the tuning pairs",
        "grid": rows, "chosen": {"sigma": best["sigma"], "iters": best["iters"]},
        "wall_seconds": time.perf_counter() - start, "machine": machine()}, indent=1))
    print("chosen", best)


def report():
    chosen = json.loads((OUT / "tune.json").read_text())["chosen"]
    subj = sorted({s for p in vxm.L2R_VAL_PAIRS for s in p})
    img = {s: half_image(s) for s in subj}
    lab = {s: vxm.load_full(s, CONFIG["data_dir"]) for s in subj}
    rows, start, load0 = [], time.perf_counter(), os.getloadavg()
    for fixed, moving in vxm.L2R_VAL_PAIRS:
        disp, seconds = register(img, moving, fixed, chosen)
        r = vxm.score_pair(disp, lab[fixed][0], lab[moving][0], lab[fixed][1])
        per = r.pop("dice_per_label")
        r["mse"] = image_mse(full_image(moving), full_image(fixed), disp, lab[fixed][1])
        rows.append({"fixed": fixed, "moving": moving, **r, "seconds": seconds,
                     **{f"dice_{i}": d for i, d in zip(vxm.L2R_LABELS, per)}})
        print(f"{fixed}<-{moving}  Dice {r['dice']:.4f}  folding {r['folding_pct']:.3f}%  "
              f"{seconds:.1f} s", flush=True)
    out = Path(CONFIG["out_dir"]) / "eval" / "demons.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    secs = [r["seconds"] for r in rows]
    (OUT / "report.json").write_text(json.dumps({
        **chosen, "dice": float(np.mean([r["dice"] for r in rows])),
        "seconds_median": float(np.median(secs)), "seconds_total": float(np.sum(secs)),
        "wall_seconds": time.perf_counter() - start,
        "machine": {**machine(), "load_avg_at_start": load0}}, indent=1))
    print(f"wrote {out}; median {np.median(secs):.1f} s/pair")


def cputime():
    """Network inference on the CPU with THREADS threads, timed like run.py's evaluate()."""
    subj = sorted({s for p in vxm.L2R_VAL_PAIRS for s in p})
    img = {s: vxm.load_subject(s, CONFIG)["img"][None] for s in subj}
    result = {}
    for exps in EXPERIMENTS.values():
        for exp in exps:
            p = Path(CONFIG["out_dir"]) / exp["name"] / "best.pt"
            if not p.exists():
                continue
            m = vxm.UNet(); m.load_state_dict(torch.load(p, map_location="cpu")); m.eval()
            diffeo, secs = exp.get("diffeo", False), []
            for fixed, moving in vxm.L2R_VAL_PAIRS:
                t = time.perf_counter()
                with torch.no_grad():
                    u, _ = vxm.displacement(m, img[moving], img[fixed], diffeo)
                vxm.upsample_field(u, FULL)
                secs.append(time.perf_counter() - t)
            result[exp["name"]] = {"seconds_median": float(np.median(secs)), "diffeo": diffeo}
            print(f"{exp['name']:<22s} {np.median(secs):.2f} s/pair on CPU", flush=True)
    (OUT / "cpu_timing.json").write_text(json.dumps({"networks": result, "machine": machine()},
                                                    indent=1))


if __name__ == "__main__":
    {"tune": tune, "report": report, "cputime": cputime}[sys.argv[1]]()
