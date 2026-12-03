"""Check whether synchronized, single-camera or shared ball motion predicts the archived loss before scoring the wrist."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_right_low_motion import fit_launch_velocity, predict
from fit_joint_tip_origins import sources
from fit_table_pair import scene
from fit_wrist_response import load
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_loaded_opening import initialize
from train_profile_preparation import evaluate, gpu_checks
from train_return_axis import read
from train_surveyed_lift import inputs
from train_table_pair_wrist import jobs

from sim import eval_retention as ev
from sim.retention_contact import Contact


def infer(args):
    c, count, t, obs = args
    t = np.asarray(t)
    opt = dict(c["options"], contact=Contact(*c["contact"]))
    v = fit_launch_velocity(ev.ENV, opt, t, np.array(obs["fit"]), count)
    c["options"]["velocity_mm_s"] = v.tolist()
    errors = {}
    try:
        pred = predict(ev.ENV, opt, v, t)
    except RuntimeError as exc:
        if str(exc) != "ball fell within forecast window":
            raise
        pred = None
    if len(t) > count and pred is not None:
        for name in ("wrist", "diameter"):
            xy = np.array(obs[name])
            residual = (pred[count:] - pred[count - 1]) - (xy[count:] - xy[count - 1])
            errors[name] = float(np.mean(np.sum(residual**2, axis=1)) ** 0.5)
    return c, errors


def main(out, workers, wrist_model):
    prior = out.parent / "table-pair6"
    raw, _, _ = sources(prior)
    optical = read(prior / "side-paths.json")
    prefix = "shared-camera" if wrist_model == "centroid" else f"shared-{wrist_model}"
    if wrist_model != "centroid":
        for name, v in read(out / "wrist-sphere.json")["paths"].items():
            optical[name].update(wrist_xy=v[wrist_model + "_xy"], wrist_t=v["wrist_t"])
    cam = read(prior / "side-camera-calibration.json")
    phys = load(prior / "camera-physics.jsonl.gz")
    models = {g: read(prior / f"joint-{g}-frozen.json") for g in ("tip", "table")}
    old = read(prior / "side-table-control-selection.json")["chosen"]
    active = old["0"]["config"]
    motor = read(prior / "high-roll-records.json")
    _, pitch, _ = inputs(prior.parent / "surveyed-tip6")
    args = []
    optics = {}
    for name, r in optical.items():
        g = name.split("-")[0]
        source = raw[name + "@side"]
        t = np.array(r["t"])
        valid = t <= r["wrist_t"][-1]
        t = t[valid]
        w = np.column_stack(
            [np.interp(t, r["wrist_t"], axis) for axis in np.array(r["wrist_xy"]).T]
        )
        s = np.array(cam["fits"][name][str(cam["focal"])]["joint"]["xy"])[valid]
        delta = (w - w[0] + s - s[0]) / 2
        merged = (w + s) / 2
        optics[name] = {
            "t": t.tolist(),
            "wrist": w.tolist(),
            "diameter": s.tolist(),
            "loss": source["side_loss_s"],
        }
        modes = {
            "wrist": w,
            "diameter": s,
            "midpoint": merged,
            "wrist-shared": w[0] + delta,
            "diameter-shared": s[0] + delta,
        }
        if wrist_model != "centroid":
            modes = {"wrist": w, "midpoint": merged}
        for mode, xy in modes.items():
            for count in (3, 4):
                if count > len(t):
                    continue
                for r0 in phys:
                    if r0["index"] != name + "@diameter":
                        continue
                    k = r0["key"]
                    c = scene(
                        dict(source, xy=xy.tolist()),
                        f"{name}@{mode}-{count}",
                        k,
                        models[g][k],
                        r0["mu"],
                        r0["spin"],
                        [0, 0],
                        3,
                    )
                    args.append(
                        (
                            c,
                            count,
                            (t - t[0]).tolist(),
                            {
                                "fit": xy.tolist(),
                                "wrist": w.tolist(),
                                "diameter": s.tolist(),
                            },
                        )
                    )
    save(out / f"{prefix}-inputs.json", optics)
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=({"active": active},)
    ) as pool:
        inferred = list(pool.map(infer, args, chunksize=2))
        passive = [(c, {}, "fixed", "recorded") for c, _ in inferred]
        cpu = list(pool.map(evaluate, passive, chunksize=3))
        paired = gpu_checks(passive, cpu, None, batch_size=48)
        saved = []
        work = []
        for (c, err), r in zip(inferred, paired, strict=True):
            label = c["id"].split("/")[1]
            name = label.split("@")[0]
            lo, hi = optics[name]["loss"]
            accept = all(lo <= v <= hi for v in (r["time_s"], r["gpu"]["time_s"]))
            saved.append(
                dict(
                    r,
                    window=[lo, hi],
                    matched=accept,
                    velocity=c["options"]["velocity_mm_s"],
                    held_path_rmse_mm=err,
                )
            )
            if not accept:
                continue
            ref = old["0" if name == "table-0" else "1"]["prepare"]
            prepped = dict(c, options=dict(c["options"], horizon=60))
            work.extend(
                j
                for j in jobs(
                    [prepped],
                    [("prepared", "active")],
                    {"prepared": ref},
                    pitch,
                    motor,
                    "test",
                )
                if j[0]["id"].endswith(("/prior/prior/1", "/refit/refit/0.5"))
            )
        write_rows(out / f"{prefix}-physics.jsonl.gz", saved)
        cpu = list(pool.map(evaluate, work, chunksize=4))
    checked = gpu_checks(work, cpu, active, batch_size=48)
    assert len(checked) == len(work) == 2 * sum(r["matched"] for r in saved)
    write_rows(out / f"{prefix}-control.jsonl.gz", checked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--wrist-model", choices=("centroid", "sphere", "affine"), default="centroid")
    a = p.parse_args()
    main(a.out, a.workers, a.wrist_model)
