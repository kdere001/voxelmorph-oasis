"""Half-resolution experiments.

    python run.py plain      # train every run in EXPERIMENTS["plain"] (or diffeo, seeds)
    python run.py status     # how far each run has got
    python run.py eval       # score every run's best.pt on the 19 official pairs, at 1 mm

Every run saves last.pt (weights, optimiser, step, RNG state, history) every
CONFIG["val_every"] steps, so rerunning the same command resumes where it stopped and
skips runs that are finished. To train a run longer, raise its "steps" and rerun.
"""
import csv, json, os, sys, time, traceback
from pathlib import Path

import numpy as np
import torch

import vxm

CONFIG = dict(
    data_dir  = "data/OASIS",
    cache_dir = "data/half",
    out_dir   = "results/half",
    # Resolution. Quarter is (40, 56, 48), half (80, 112, 96), full (160, 224, 192).
    # Full needs a large GPU: on a 16 GB M2 it used 13.4 GB and took 130 s per step.
    shape     = (80, 112, 96),
    seed      = 0,
    lr        = 1e-3,
    val_every = 250,
    grad_clip = 1.0,
)

# Fixed before any training. The report subjects (the 19 official Learn2Reg validation
# pairs) are never loaded here: they are only used for the final scoring.
TRAIN_SUBJECTS  = [f"{i:04d}" for i in range(1, 385)]     # 0001-0384
SELECT_SUBJECTS = [f"{i:04d}" for i in range(385, 395)]   # 0385-0394, picks best.pt
REPORT_SUBJECTS = [f"{i:04d}" for i in range(395, 415)]   # 0395-0414, never trained on
assert not set(REPORT_SUBJECTS) & set(TRAIN_SUBJECTS + SELECT_SUBJECTS)

EXPERIMENTS = {
    # The plain network outputs the displacement field directly. Dice was still rising as
    # lambda fell from 0.5 to 0.1, so 0.03 was added to extend the sweep below 0.1.
    "plain": [
        dict(name="plain_lam0.5", lam=0.5, steps=4000),
        dict(name="plain_lam0.1", lam=0.1, steps=4000),
        dict(name="plain_lam2",   lam=2.0, steps=4000),
        dict(name="plain_lam0.03", lam=0.03, steps=4000),
    ],
    # diffeo: the network outputs a velocity field, integrated by scaling and squaring
    # (vxm.integrate); lambda then penalises the velocity, so it is not the same scale as
    # plain lambda.
    "diffeo": [
        dict(name="diffeo_lam0.1", lam=0.1, steps=4000, diffeo=True),
        dict(name="diffeo_lam0.03", lam=0.03, steps=4000, diffeo=True),
    ],
    # A second seed (different initial weights and training-pair order) of the best
    # diffeomorphic run, the best plain run and plain at the same lambda as the diffeo run,
    # so the differences between them can be compared with the run-to-run spread.
    "seeds": [
        dict(name="diffeo_lam0.1_seed1", lam=0.1, steps=4000, diffeo=True, seed=1),
        dict(name="plain_lam0.03_seed1", lam=0.03, steps=4000, seed=1),
        dict(name="plain_lam0.1_seed1", lam=0.1, steps=4000, seed=1),
    ],
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def save_atomic(obj, path):
    """Write to a temporary file, then rename: a crash mid-write cannot corrupt `path`."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_history(history, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "train_loss", "train_sim", "grad_norm", "val_loss",
                                           "val_sim", "val_sd", "seconds"])
        w.writeheader(); w.writerows(history)
    os.replace(tmp, path)


def load_images(subjects):
    """Images only (training never sees labels), on the GPU."""
    return {s: vxm.load_subject(s, CONFIG)["img"][None].to(vxm.DEVICE) for s in subjects}


def validate(model, vol, pairs, lam, diffeo):
    model.eval()
    tot, sim = [], []
    with torch.no_grad():
        for a, b in pairs:
            u, r = vxm.displacement(model, vol[a], vol[b], diffeo)
            s = vxm.mse(vxm.warp(vol[a], u), vol[b])
            tot.append((s + lam * vxm.smoothness(r)).item()); sim.append(s.item())
    model.train()
    return float(np.mean(tot)), float(np.mean(sim)), float(np.std(sim))


def train_run(exp, vol):
    d = Path(CONFIG["out_dir"]) / exp["name"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({**CONFIG, **exp,
                                               "train": "0001-0384", "select": "0385-0394"}, indent=1))
    lam, steps, diffeo = exp["lam"], exp["steps"], exp.get("diffeo", False)
    seed = exp.get("seed", CONFIG["seed"])

    torch.manual_seed(seed)
    model = vxm.UNet().to(vxm.DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    rng = np.random.default_rng(seed + 1)
    state = {"step": 0, "best_sim": float("inf"), "best_step": 0, "history": [], "skipped": 0}

    if (d / "last.pt").exists():
        ck = torch.load(d / "last.pt", map_location=vxm.DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]; torch.set_rng_state(ck["torch_rng"].cpu())
        state = ck["state"]
        if state["step"] >= steps:
            log(f"{exp['name']}: finished ({state['step']} steps), skipping")
            return
        log(f"{exp['name']}: resuming at step {state['step']}")
    else:
        log(f"{exp['name']}: starting, lambda={lam}, {steps} steps, diffeo={diffeo}")

    train_pairs = [(a, b) for a in TRAIN_SUBJECTS for b in TRAIN_SUBJECTS if a != b]
    val_pairs = [(a, b) for a in SELECT_SUBJECTS for b in SELECT_SUBJECTS if a != b]

    def checkpoint():
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(),
                     "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                     "state": state, "config": {**CONFIG, **exp}}, d / "last.pt")
        write_history(state["history"], d / "history.csv")

    t0, t_block, bad_in_row = time.perf_counter(), time.perf_counter(), 0
    seconds0, block_start = state.get("seconds", 0.0), state["step"]
    model.train()
    for step in range(state["step"] + 1, steps + 1):
        a, b = train_pairs[int(rng.integers(len(train_pairs)))]
        opt.zero_grad(set_to_none=True)
        u, r = vxm.displacement(model, vol[a], vol[b], diffeo)
        sim = vxm.mse(vxm.warp(vol[a], u), vol[b])
        sm = vxm.smoothness(r)
        loss = sim + lam * sm
        if not torch.isfinite(loss):
            # Skip the update rather than poison the weights. Many in a row means the
            # run itself has gone wrong: stop, and the restart resumes from last.pt.
            state["skipped"] += 1; bad_in_row += 1
            log(f"{exp['name']}: non-finite loss at step {step}, skipped")
            if bad_in_row >= 20:
                raise RuntimeError("20 non-finite losses in a row")
            continue
        bad_in_row = 0
        loss.backward()
        # The norm before clipping, logged so a loss spike can be traced to its gradients.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"]).item()
        opt.step()

        row = {"step": step, "train_loss": loss.item(), "train_sim": sim.item(),
               "grad_norm": grad_norm, "val_loss": "", "val_sim": "", "val_sd": "", "seconds": ""}
        if step == 1 or step % CONFIG["val_every"] == 0 or step == steps:
            vl, vs, vsd = validate(model, vol, val_pairs, lam, diffeo)
            state["seconds"] = seconds0 + time.perf_counter() - t0   # training time, all sessions
            row.update(val_loss=vl, val_sim=vs, val_sd=vsd, seconds=round(state["seconds"], 1))
            if vs < state["best_sim"]:
                state["best_sim"], state["best_step"] = vs, step
                save_atomic(model.state_dict(), d / "best.pt")
            state["history"].append(row); state["step"] = step
            checkpoint()
            per_step = (time.perf_counter() - t_block) / max(1, step - block_start)
            t_block, block_start = time.perf_counter(), step
            log(f"{exp['name']}: step {step}/{steps}  train {loss.item():.5f}  "
                f"val {vl:.5f} (sim {vs:.5f} +- {vsd:.5f})  best step {state['best_step']}  "
                f"{per_step:.2f} s/step incl. validation")
        else:
            state["history"].append(row); state["step"] = step

    checkpoint()
    log(f"{exp['name']}: done, best step {state['best_step']} (val sim {state['best_sim']:.6f})")


def evaluate():
    """Score every finished run's best.pt, and the no-registration floor, on the 19 official
    Learn2Reg validation pairs at 1 mm. Writes results/half/eval/<method>.csv (one row per
    pair) and results/half/metrics.json (the summary). Reruns from the saved weights."""
    out = Path(CONFIG["out_dir"]) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    full = (160, 224, 192)
    subjects = sorted({s for p in vxm.L2R_VAL_PAIRS for s in p})
    img = {s: vxm.load_subject(s, CONFIG)["img"][None].to(vxm.DEVICE) for s in subjects}
    lab = {s: vxm.load_full(s, CONFIG["data_dir"]) for s in subjects}

    methods = {"identity": None}
    for exps in EXPERIMENTS.values():
        for exp in exps:
            p = Path(CONFIG["out_dir"]) / exp["name"] / "best.pt"
            if p.exists():
                m = vxm.UNet().to(vxm.DEVICE)
                m.load_state_dict(torch.load(p, map_location=vxm.DEVICE)); m.eval()
                methods[exp["name"]] = (m, exp.get("diffeo", False))

    summary = {}
    for name, method in methods.items():
        rows = []
        for fixed, moving in vxm.L2R_VAL_PAIRS:
            t = time.perf_counter()
            if method is None:
                disp = np.zeros((3, *full), np.float32)
            else:
                with torch.no_grad():
                    u, _ = vxm.displacement(method[0], img[moving], img[fixed], method[1])
                if vxm.DEVICE.type == "mps": torch.mps.synchronize()
                disp = vxm.upsample_field(u, full)
            seconds = time.perf_counter() - t
            r = vxm.score_pair(disp, lab[fixed][0], lab[moving][0], lab[fixed][1])
            per = r.pop("dice_per_label")
            rows.append({"fixed": fixed, "moving": moving, **r, "seconds": seconds,
                         **{f"dice_{i}": d for i, d in zip(vxm.L2R_LABELS, per)}})
        with open(out / f"{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        col = lambda k: np.array([r[k] for r in rows], dtype=float)
        summary[name] = {"dice": col("dice").mean(), "dice_sd": col("dice").std(),
                         "dice30": float(np.quantile(col("dice"), 0.3)),   # as Learn2Reg
                         "hd95": col("hd95").mean(), "sdlogj_l2r": col("sdlogj_l2r").mean(),
                         "sdlogj": col("sdlogj").mean(), "folding_pct": col("folding_pct").mean(),
                         "seconds": float(np.median(col("seconds")))}
        s = summary[name]
        log(f"eval {name:<14s} Dice {s['dice']:.4f} +- {s['dice_sd']:.4f}  DSC30 {s['dice30']:.4f}  "
            f"HD95 {s['hd95']:.2f}  SDlogJ(L2R) {s['sdlogj_l2r']:.4f}  folding {s['folding_pct']:.3f}%")
    (Path(CONFIG["out_dir"]) / "metrics.json").write_text(
        json.dumps({k: {kk: float(vv) for kk, vv in v.items()} for k, v in summary.items()}, indent=1))


def status():
    for group, exps in EXPERIMENTS.items():
        for exp in exps:
            p = Path(CONFIG["out_dir"]) / exp["name"] / "last.pt"
            if p.exists():
                s = torch.load(p, map_location="cpu", weights_only=False)["state"]
                print(f"{group:<7s} {exp['name']:<14s} step {s['step']:>5d}/{exp['steps']}  "
                      f"best step {s['best_step']}  skipped {s['skipped']}")
            else:
                print(f"{group:<7s} {exp['name']:<14s} not started")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "status":
        status()
    elif what == "eval":
        evaluate()
    elif what in EXPERIMENTS:
        log(f"{what}: device {vxm.DEVICE}, loading {len(TRAIN_SUBJECTS) + len(SELECT_SUBJECTS)} subjects")
        vol = load_images(TRAIN_SUBJECTS + SELECT_SUBJECTS)
        failed = []
        for exp in EXPERIMENTS[what]:
            try:
                train_run(exp, vol)
            except Exception:
                # One broken run must not stop the others. Exiting with an error at the
                # end makes train.sh restart, which retries it from its last.pt.
                log(f"{exp['name']}: FAILED\n{traceback.format_exc()}")
                failed.append(exp["name"])
        if failed:
            sys.exit(f"{what}: failed runs {failed}")
        log(f"{what}: all runs finished")
    else:
        sys.exit(__doc__)
