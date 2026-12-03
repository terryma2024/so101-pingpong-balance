"""Replay the two CPU retention cases with full geometry and live wrist readings."""

from pathlib import Path
import sys, time, threading
import numpy as np
import mujoco.viewer

root = Path(__file__).resolve().parents[2]
study = root / "experiments/2026-12-02-retention"
sys.path[:0] = [str(root), str(study)]
from check_shared_long_hold import sources, read, scene, load, jobs, inputs
from sim.retention_contact import Contact
from sim.retention_edge_pulse import EdgePulseFeedback
from sim import eval_retention as ev

out = study / "evaluation/wrist-policy"
prior = out / "table-pair6"
rev = out / "reversal6"
raw, _, _ = sources(prior)
ctrl = read(prior / "side-table-control-selection.json")["chosen"]["1"]
row = next(
    r
    for r in load(rev / "shared-affine-physics.jsonl.gz")
    if r["id"] == "table/tip-2@wrist-4/joint-3-091/0.04/0"
)
xy = read(rev / "shared-affine-inputs.json")["tip-2"]["wrist"][0]
key = "joint-3-091"
c = scene(
    dict(raw["tip-2@side"], xy=[xy]),
    "tip-2@wrist-4",
    key,
    read(prior / "joint-tip-frozen.json")[key],
    0.04,
    0,
    row["velocity"],
    300,
)
_, pitch, _ = inputs(out / "surveyed-tip6")
c, opt, _, _ = next(
    j
    for j in jobs(
        [c],
        [("prepared", "active")],
        {"prepared": ctrl["prepare"]},
        pitch,
        read(prior / "high-roll-records.json"),
        "test",
    )
    if j[0]["id"].endswith("/prior/prior/1")
)
from sim.retention_pulse import PulseEnv


class ViewerEnv(PulseEnv):
    @staticmethod
    def _load_model(light, grip_rot_deg, tray, *, measured_mount=False):
        return PulseEnv._load_model(
            False, grip_rot_deg, tray, measured_mount=measured_mount
        )


env = ViewerEnv()

ev.init_worker([("base", out / "surveyed-tip6/general-base-policy.json")], True)
devprep = dict(
    ev.LEVEL_POLICIES.get("base", {}), empty_wrist_directions=ev.PREPARATIONS["base"]
)
devcfg = ev.PULSES["base"][1]
from queue import SimpleQueue
from sim.retention_env import RETENTION_GUARD_RADIUS_MM

events = SimpleQueue()
case = next(v for v in ev.cases("dev6", 72, 60, True) if v["id"] == "dev6-09-0001")
scenes = [
    (case, devprep, devcfg, "Moving ball / dev6-09-0001"),
    (c, opt, ctrl["config"], "Five-minute release / tip-2"),
]


def start(i):
    case, prep, cfg, label = scenes[i]
    obs, _ = env.reset(
        seed=case["seed"],
        options=dict(case["options"] | prep, contact=Contact(*case["contact"])),
    )
    return obs, EdgePulseFeedback(cfg), env.enc.copy(), label


i = 1
obs, actor, origin, label = start(i)


def keys(k):
    if k in (49, 50, 82):
        events.put(k)


with mujoco.viewer.launch_passive(
    env.m, env.d, key_callback=keys, show_left_ui=False, show_right_ui=False
) as ui:
    ui.cam.distance = 0.68
    ui.cam.elevation = -40
    ui.cam.azimuth = 0
    while ui.is_running():
        t = time.monotonic()
        with ui.lock():
            # MuJoCo also binds the case keys to geometry group visibility.
            ui.opt.geomgroup[1:3] = 1
            while not events.empty():
                k = events.get()
                if k in (49, 50):
                    i = k - 49
                obs, actor, origin, label = start(i)
            if env.tick == 0:
                ui.cam.lookat[:] = 0.76 * env.d.xpos[env.ball_body] + [0, 0, 0.025]
            a = actor.step(obs) if env.hold_reason is None else np.zeros(2)
            obs, _, term, trunc, _ = env.step(a, start_pulse=actor.started == env.tick)
            deg = np.rad2deg((env.enc - origin) * env.wrist_radians_per_count)
        slow = env.tick < 60
        ui.set_texts(
            (
                None,
                None,
                label
                + "\nSim time / playback\nCommand roll / pitch\nEncoder roll / pitch\nMotion since release\nControl\nKeys",
                f"CPU MuJoCo | guard {RETENTION_GUARD_RADIUS_MM / 10:g} cm\n{env.tick / 30:.2f} s / "
                + ("0.25x" if slow else "1x")
                + f"\n{env.goal[0]:.0f} / {env.goal[1]:.0f} counts\n{env.enc[0]:.1f} / {env.enc[1]:.1f} counts\n{deg[0]:+.2f} / {deg[1]:+.2f} deg\n{env.hold_reason or 'feedback'}\n1 moving | 2 five-minute | R replay",
            )
        )
        ui.sync()
        if term or trunc:
            events.put(82)
        time.sleep(max(0, (4 if slow else 1) / 30 - (time.monotonic() - t)))
