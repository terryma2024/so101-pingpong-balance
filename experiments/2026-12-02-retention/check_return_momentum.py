"""Carry simulated rolling momentum from pre-action rest to the recorded wrist feedback takeover."""

import argparse
import json
from copy import copy
from functools import partial
from pathlib import Path

import check_moving_paths as replay
import check_return_corridors as prev
import fit_interior_tilt as still
import fit_launch_twist as twist
import fit_tip_exit as tip
import mujoco
import numpy as np
import recorded_takeover
from fit_rest_return import EARLY, MOVING, STEP, prepare
from settled_roll_study import write_rows
from train_camera_feedback import save
from train_cross_backend_roll import paired
from train_moving_return import draws
from train_printed_feedback import spec

from sim.retention_mjwarp import WarpRelease


def init(out, prior, surface="central"):
    if surface == "terminal":
        import fit_terminal_timing as terminal

        terminal.init(out, prior)
        choice = json.loads((out / "terminal-fit.json").read_bytes())
        core, prev.PATCH = terminal.physics(choice["params"])
        return core
    if surface in ("contact", "refined-contact"):
        import fit_return_contact as fit_contact

        fit_contact.init(out, prior)
        choice = json.loads((out / (surface + "-fit.json")).read_bytes())
        core, prev.PATCH = fit_contact.physics(choice["params"][choice["selected"]])
        return core
    if surface == "tip":
        tip.init(out, prior)
        fit = json.loads((out / "tip-fit.json").read_bytes())
        return tip.environment(fit["params"][fit["selected"]])
    fit = json.loads((out / "twist-fit.json").read_bytes())
    chosen = fit["finalists"][fit["selected"]]
    twist.init(out, prior, chosen["outer"])
    core = twist.set_trial(chosen["params"])
    return core


def active_init(out, prior, surface="central"):
    recorded_takeover.init_worker()
    init(out, prior, surface)
    recorded_takeover.ENV = still.ENV


def quant(e, q, v):
    d = e.d
    d.qpos[:] = q
    d.qvel[:] = v
    mujoco.mj_forward(e.m, d)
    centre, n, u, w = e.blade_frame()
    basis = np.stack([u, w, n])
    twist6 = np.empty(6)
    mujoco.mj_objectVelocity(e.m, d, mujoco.mjtObj.mjOBJ_SITE, e.face_site, twist6, 0)
    p = d.qpos[e.ball_qadr : e.ball_qadr + 3] - centre
    va = e.ball_vadr
    vel = basis @ (d.qvel[va : va + 3] - twist6[3:] - np.cross(twist6[:3], p))
    spin = basis @ (
        d.xmat[e.ball_body].reshape(3, 3) @ d.qvel[va + 3 : va + 6] - twist6[:3]
    )
    return {
        "xy_mm": (basis[:2] @ p * 1000).tolist(),
        "v_mm_s": (vel[:2] * 1000).tolist(),
        "spin_rad_s": spin.tolist(),
    }


def capture(core, anchors):
    jobs = []
    src = []
    steps = []
    for c in anchors:
        n = c["name"]
        a, r = prev.TRACK[n]
        count = round((c["receipt_s"] - r["start_s"]) * 30)
        begin = c["receipt_s"] - count / 30
        j = (a, core, n, 0, dict(r, start_s=begin, slip_patch=prev.PATCH))
        e = prepare(j)
        s = copy(e)
        s.m, s.d = copy(e.m), copy(e.d)
        jobs.append(j)
        src.append(s)
        steps.append(count)
    batch = WarpRelease(src[0], 1, src[1:])
    for w in batch.worlds:
        replay.impose(w)
    saved = {}
    for tick in range(1, max(steps) + 1):
        batch.step([(0, 0)] * len(src), [False] * len(src))
        if tick not in steps:
            continue
        q = batch.data.qpos.numpy()
        v = batch.data.qvel.numpy()
        support = batch.status.numpy()[:, 4]
        for i, t in enumerate(steps):
            if t == tick:
                saved[i] = dict(quant(src[i], q[i], v[i]), supported=bool(support[i]))
    result = []
    for i, (j, c) in enumerate(zip(jobs, anchors, strict=True)):
        e = prepare(j)
        replay.impose(e)
        try:
            for _ in range(steps[i]):
                _, _, fell, end, _ = e.step((0, 0))
                if fell or end:
                    raise ValueError("recorded takeover after passive run ended")
            a = dict(
                quant(e, e.d.qpos.copy(), e.d.qvel.copy()),
                supported=bool(e._ball_contacts(e.blade_frame()[1])[0]),
            )
        finally:
            del e._wrist_motion
        result.append(
            {
                "name": c["name"],
                "stage": c["stage"],
                "cut": c["receipt_s"],
                "camera_xy": c["position"],
                "camera_v": c["velocity"],
                "cpu": a,
                "gpu": saved[i],
            }
        )
    return result


def handoff_cases(out, prior, seed, stages, surface="central"):
    return handoff_cases_from_core(init(out, prior, surface), seed, stages)


def handoff_cases_from_core(core, seed, stages):
    source = list(draws(MOVING, ["opt-6-43"], [EARLY, STEP], seed, stages))
    states = capture(core, [c for c, _, _, _, _ in source])
    cases = []
    meta = []
    for state, (c, _, _, _, delay) in zip(states, source, strict=True):
        for engine in ("cpu", "gpu"):
            k = state[engine]
            if not k["supported"]:
                raise ValueError("unsupported sphere at takeover")
            for mode in ("camera", "simulated"):
                pos = c["position"] if mode == "camera" else k["xy_mm"]
                vel = c["velocity"] if mode == "camera" else k["v_mm_s"]
                a = dict(
                    c,
                    position=pos,
                    velocity=vel,
                    radius=float(np.linalg.norm(pos)),
                    slip_patch=prev.PATCH,
                )
                p = core.copy()
                p[4:6] = (np.array(p[4:6]) + c["grade_delta"]).tolist()
                cases.append((a, p, f"{mode}/{engine}", k["spin_rad_s"], delay))
                meta.append(
                    {
                        "stage": c["stage"],
                        "name": c["name"],
                        "mode": mode,
                        "spin_source": engine,
                    }
                )
    return states, cases, meta


def main(out, prior, workers, horizon, surface):
    prefix = "handoff" if surface == "central" else surface + "-handoff"
    states, cases, meta = handoff_cases(out, prior, 470399, [0, 2, 5], surface)
    save(out / f"{prefix}-kinematics.json", states)
    base = json.loads((MOVING / "joint-policy.json").read_bytes())
    axis = json.loads((out / "axis-policy.json").read_bytes())
    save(out / f"{prefix}-inputs.json", {"seed": 470399, "cases": spec(cases)})
    policies = [("fixed", None), ("joint", base), ("axis", axis)]
    if surface in ("contact", "refined-contact", "terminal"):
        settled = json.loads((out / "settled-axis-policy.json").read_bytes())
        policies.append(("settled", settled))
    # All continuations use the same real camera and register prefix. Only the hidden launch
    # kinematics differ. Takeover resets height to contact and resolves velocity in the new plane.
    raw = paired(
        cases,
        policies,
        horizon,
        workers,
        initialize=partial(active_init, out, prior, surface),
    )
    write_rows(
        out / f"{prefix}-{horizon}.jsonl.gz",
        [dict(meta[i // len(policies)], **r) for i, r in enumerate(raw)],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", type=Path, default=MOVING.parent / "entry-motion6")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--horizon", type=int, default=60)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--distal", dest="surface", action="store_const", const="tip")
    group.add_argument(
        "--contact", dest="surface", action="store_const", const="contact"
    )
    group.add_argument(
        "--refined", dest="surface", action="store_const", const="refined-contact"
    )
    group.add_argument(
        "--terminal", dest="surface", action="store_const", const="terminal"
    )
    p.set_defaults(surface="central")
    a = p.parse_args()
    main(a.out, a.prior, a.workers, a.horizon, a.surface)
