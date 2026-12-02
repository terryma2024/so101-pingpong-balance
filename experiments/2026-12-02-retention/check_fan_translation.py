"""Replay translation of the fan origin left unexplained by the two measured wrist angles."""

import argparse
import json
from copy import copy
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import cv2
import fit_interior_tilt as still
import mujoco
import numpy as np
from check_outline_rim import RimEnv
from fit_deceleration_surface import height
from fit_entry_fold import FoldEnv
from fit_rest_return import MOVING, PRIOR, metrics, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.retention_env import COUNT
from sim.retention_mjwarp import WarpRelease
from sim.train_retention_pulse import outcome


def origin_motion(job, rows):
    e = prepare(job)
    name = job[0]["name"]
    t = np.array([r["t"] - 0.04 for r in rows])
    pose = np.array([r["pose"] for r in rows])
    quiet = t < -0.15
    rot = cv2.Rodrigues(np.median(pose[quiet, :3], axis=0))[0]
    observed = (pose[:, 3:] - np.median(pose[quiet, 3:], axis=0)) @ rot
    ctr, n, u, w = e.blade_frame()
    basis = np.stack([u, w, n])
    mt, enc = replay.registers(name)
    rigid = []
    for at in t:
        pos = np.array([np.interp(at, mt, col) for col in enc.T])
        e.d.qpos[e.q_adr] = e.q0
        e.d.qpos[e.q_adr[[4, 3]]] += (pos - e.start) * COUNT
        mujoco.mj_forward(e.m, e.d)
        rigid.append((e.blade_frame()[0] - ctr) @ basis.T * 1000)
    excess = observed - np.array(rigid)
    return t, observed, np.array(rigid), excess, basis


def velocity(t, delta, at, span):
    grid = t - at
    use = abs(grid) < span
    if use.sum() < 3:
        return np.zeros(3)
    weights = 1 - (grid[use] / span) ** 2
    v = np.polyfit(grid[use], delta[use], 2, w=weights)[1]
    # Both wrists and the registered fixture have stationary periods on either side.
    # Taper the fitted velocity before differencing it; total imposed impulse then closes.
    ramp = np.clip((at + 0.25) / 0.25, 0, 1) * np.clip((1.55 - at) / 0.30, 0, 1)
    return v * ramp


def main(out):
    def read(p):
        return json.loads(p.read_bytes())

    rest = MOVING.parent / "rest-roll6"
    fold = read(out / "fold-fit.json")
    slope = read(out / "inferred-slope.json")
    brake = read(out / "outer-brake-fit.json")
    scale, i = brake["selected"].split("/")
    coef = float(scale) * np.array(slope["models"][brake["outer"]])
    patch = brake["patches"][int(i)]
    old = read(rest / "excursion-fit.json")
    raw = read(MOVING / "moving-side.json")
    tracks = records()
    allrows = []
    measurement = {}
    for label, core, terrain, local, spot in [
        (
            "archive",
            read(PRIOR / "observed-grade-fit.json")["models"]["opt-6-43"],
            None,
            None,
            None,
        ),
        ("outer", old["models"][old["selected"]], coef, None, patch),
        ("fold", fold["physics"], coef, fold["fold"], patch),
    ]:
        if terrain is None:
            still.init()
        elif local is None:
            still.ENV = RimEnv(0, None, right_surface=partial(height, coef=terrain))
        else:
            still.ENV = FoldEnv(terrain)
            still.ENV.fold = local
        jobs = []
        accelerations = []
        sources = []
        for n, (c, r0) in tracks.items():
            r = dict(r0, slip_patch=spot)
            j = (c, core, label, 0, r)
            t, obs, kin, delta, basis = origin_motion(j, raw[n]["rows"])
            mt = np.arange(75) / 30 + r["start_s"]
            motion = (t >= 0) & (t <= 1.4)
            resting = t < -0.15
            measurement[n] = {
                "time": t.tolist(),
                "optical_mm": obs.tolist(),
                "rigid_mm": kin.tolist(),
                "residual_mm": delta.tolist(),
                "motion_peak_to_peak_mm": np.ptp(delta[motion], 0).tolist(),
                "rest_rms_mm": np.mean(delta[resting] ** 2, 0) ** 0.5,
            }
            measurement[n]["rest_rms_mm"] = measurement[n]["rest_rms_mm"].tolist()
            for span in (0.0, 0.24, 0.36, 0.48):
                v = (
                    np.stack([velocity(t, delta, at, span) for at in mt])
                    if span
                    else np.zeros((len(mt), 3))
                )
                acc = np.diff(v, axis=0) * 30
                accelerations.append(-acc @ basis / 1000)
                measurement[n].setdefault("peak_residual_speed_mm_s", {})[str(span)] = (
                    np.max(abs(v), axis=0).tolist()
                )
                e = prepare(j)
                replay.impose(e)
                path = [c["position"]]
                for tick in range(310):
                    e.d.xfrc_applied[e.ball_body, :3] = (
                        accelerations[-1][tick] if tick < len(acc) else np.zeros(3)
                    ) * e.m.body_mass[e.ball_body]
                    _, _, fell, end, _ = e.step((0, 0))
                    path.append(e.truth[-1].copy())
                    if fell or end:
                        break
                else:
                    raise RuntimeError("unresolved recorded trajectory")
                a = replay.summarize(
                    r, path, e.fall_s if fell else e.horizon_s, bool(fell)
                )
                del e._wrist_motion
                jobs.append((j, span, a))
                # CPU integration mutates encoder and camera histories in place. Snapshot only a fresh reset.
                fresh = prepare(j)
                s = copy(fresh)
                s.m, s.d = copy(fresh.m), copy(fresh.d)
                sources.append(s)
        batch = WarpRelease(sources[0], 1, sources[1:])
        paths = [[j[0]["position"]] for j, _, _ in jobs]
        for w in batch.worlds:
            replay.impose(w)
        forces = np.zeros((len(jobs), sources[0].m.nbody, 6), np.float32)
        tick = 0
        while not batch.done.all():
            live = np.flatnonzero(~batch.done)
            for k, e in enumerate(sources):
                a = accelerations[k]
                forces[k, e.ball_body, :3] = (
                    a[tick] * e.m.body_mass[e.ball_body] if tick < len(a) else 0
                )
            batch.data.xfrc_applied.assign(forces)
            batch.step([(0, 0)] * len(jobs), [False] * len(jobs))
            for k in live:
                paths[k].append(batch.worlds[k].truth[-1].copy())
            tick += 1
        for k, ((j, span, a), w) in enumerate(zip(jobs, batch.worlds, strict=True)):
            o = outcome(w)
            b = replay.summarize(j[-1], paths[k], o["time_s"], not o["censored"])
            for v in (a, b):
                v["segments"] = metrics(v, j[-1])
            allrows.append(
                {"name": j[0]["name"], "model": label, "span": span, "cpu": a, "gpu": b}
            )
    save(out / "origin-measurements.json", measurement)
    write_rows(out / "translation-paths.jsonl.gz", allrows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
