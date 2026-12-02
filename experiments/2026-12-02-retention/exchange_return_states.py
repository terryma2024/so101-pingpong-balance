"""Exchange simulated ball states at identical recorded wrist times and replay on both solvers."""

import argparse
import json
from copy import copy
from pathlib import Path

import check_moving_paths as replay
import fit_interior_tilt as still
import mujoco
import numpy as np
from fit_rest_return import MOVING, prepare, records
from settled_roll_study import write_rows
from train_camera_feedback import save

from sim.retention_mjwarp import WarpRelease

CUTS = (1.0, 1.3, 1.6, 1.9)


def rotation(q):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, q / np.linalg.norm(q))
    return mat.reshape(3, 3)


def snapshot(e, q, v, warm, xy, t, supported):
    return {
        "q": q.tolist(),
        "v": v.tolist(),
        "warm": warm.tolist(),
        "xy": np.array(xy).tolist(),
        "enc": e.enc.tolist(),
        "time": t,
        "supported": bool(supported),
    }


def capture(c, p, r):
    j = (c, p, "core", 0, r)
    e = prepare(j)
    replay.impose(e)
    s = copy(e)
    s.m, s.d = copy(e.m), copy(e.d)
    batch = WarpRelease(s, 1)
    replay.impose(batch.worlds[0])
    ticks = {round((at - r["start_s"]) * 30): at for at in CUTS}
    data = {}
    for tick in range(1, max(ticks) + 1):
        e.step((0, 0))
        batch.step([(0, 0)], [False])
        if tick not in ticks:
            continue
        t = ticks[tick]
        w = batch.worlds[0]
        if e.fall_s is not None or batch.done[0]:
            raise ValueError("ball already lost before scheduled state exchange")
        data[t] = {
            "cpu": snapshot(
                e,
                e.d.qpos,
                e.d.qvel,
                e.d.qacc_warmstart,
                e.truth[-1],
                t,
                e._ball_contacts(e.blade_frame()[1])[0],
            ),
            "gpu": snapshot(
                w,
                batch.data.qpos.numpy()[0],
                batch.data.qvel.numpy()[0],
                batch.data.qacc_warmstart.numpy()[0],
                w.truth[-1],
                t,
                batch.status.numpy()[0, 4],
            ),
        }
    del e._wrist_motion
    return data


def init_state(job):
    c, _p, _, _, _r = job
    e = prepare(job)
    st = c["state"]
    k = e.ball_vadr
    b = e.ball_qadr
    e.d.qpos[:] = st["q"]
    e.d.qvel[:] = st["v"]
    e.d.qacc_warmstart[:] = st["warm"]
    if "exchange" in c:
        other = c["exchange"]
        v = np.array(other["v"])
        if c["mix"] in ("linear", "both"):
            e.d.qvel[k : k + 3] = v[k : k + 3]
        if c["mix"] in ("angular", "both"):
            a = rotation(e.d.qpos[b + 3 : b + 7])
            o = rotation(np.array(other["q"][b + 3 : b + 7]))
            e.d.qvel[k + 3 : k + 6] = a.T @ o @ v[k + 3 : k + 6]
    e.enc = np.array(st["enc"])
    e.capture_start = st["time"]
    mujoco.mj_forward(e.m, e.d)
    e.truth[-1] = np.array(st["xy"])
    return e


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    fit = json.loads((MOVING.parent / "rest-roll6/excursion-fit.json").read_bytes())
    core = fit["models"][fit["selected"]]
    tracks = records()
    still.init()
    jobs = []
    saved = {}
    summ = []
    for n, (c, r) in tracks.items():
        st = capture(c, core, r)
        saved[n] = st
        time = np.array(r["times"]) + r["start_s"]
        xy = np.array(r["xy"])
        for t, states in st.items():
            near = abs(time - t) < 0.22
            poly = np.polyfit(time[near] - t, xy[near], 2)
            for src in ("cpu", "gpu"):
                base = states[src]
                other = states["gpu" if src == "cpu" else "cpu"]
                cfg = dict(c, state=base, receipt_s=t, position=base["xy"])
                ref = replay.reference(MOVING, n, cfg)
                ref.update(
                    {
                        k: r[k]
                        for k in (
                            "q",
                            "v",
                            "initial",
                            "observed_grade_delta",
                            "start_s",
                        )
                    }
                )
                for mix in ("original", "linear", "angular", "both"):
                    x = dict(cfg, mix=mix)
                    if mix != "original":
                        x["exchange"] = other
                    jobs.append((x, core, src, 0, ref))
                # Use the actual simulated scene to express velocities along the same axes as the side camera.
                e = init_state((cfg, core, src, 0, ref))
                center, norm, u, w = e.blade_frame()
                basis = np.array([u, w, norm])
                addr = e.ball_vadr
                ball = e.d.qpos[e.ball_qadr : e.ball_qadr + 3]
                twist = np.empty(6)
                mujoco.mj_objectVelocity(
                    e.m, e.d, mujoco.mjtObj.mjOBJ_SITE, e.face_site, twist, 0
                )
                vel = basis @ (
                    e.d.qvel[addr : addr + 3]
                    - twist[3:]
                    - np.cross(twist[:3], ball - center)
                )
                spin = basis @ (
                    rotation(e.d.qpos[e.ball_qadr + 3 : e.ball_qadr + 7])
                    @ e.d.qvel[addr + 3 : addr + 6]
                    - twist[:3]
                )
                summ.append(
                    {
                        "record": n,
                        "time": t,
                        "engine": src,
                        "xy": base["xy"],
                        "v_mm_s": (vel[:2] * 1000).tolist(),
                        "omega": spin.tolist(),
                        "observed_xy": poly[2].tolist(),
                        "observed_v_mm_s": poly[1].tolist(),
                    }
                )
    save(out / "states.json", saved)
    save(out / "entry-motion.json", summ)
    cp = [replay.cpu(j, init_state) for j in jobs]
    gp = replay.gpu(jobs, init_state)
    rows = []
    for (c, p, src, _, r), a, b in zip(jobs, cp, gp, strict=True):
        rows.append(
            {
                "name": c["name"],
                "time": c["receipt_s"],
                "source": src,
                "mix": c["mix"],
                "cpu": a,
                "gpu": b,
            }
        )
    write_rows(out / "exchanges.jsonl.gz", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args().out)
