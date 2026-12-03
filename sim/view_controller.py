"""Watch the trained PPO controller balance the ball in the live MuJoCo viewer.
Usage: uv run python -m sim.view_controller [--controller weights/controller.pt] [--rand] [--latency N] [--seed N] [--nudge SECONDS]
  --rand      domain randomization on, with the settings the controller was trained with (latency, soft servos, noisy ball state)
  --latency   force a control latency of N extra steps (33 ms each)
  --nudge S   kick the ball sideways every S seconds (you can also Ctrl+right-drag the ball with the mouse)
The policy only gets the controller observation (ball state in the blade frame + joints + recent actions); the actions are the policy mean."""
import argparse
import json
import time
from pathlib import Path
from queue import SimpleQueue

import glfw
import mujoco.viewer
import numpy as np

from sim.env import BalanceEnv
from sim.policies import controller_action, load_controller

p = argparse.ArgumentParser()
p.add_argument("--controller", default=str(Path(__file__).parent.parent / "weights/controller.pt")); p.add_argument("--rand", action="store_true")
p.add_argument("--latency", type=int, default=None); p.add_argument("--seed", type=int, default=0); p.add_argument("--nudge", type=float, default=0.0)
p.add_argument("--grip-rot", type=float, help="mount rotation (default -90°, or 0° with --session-center)")
p.add_argument("--session-center", type=Path, help="start each episode at the measured my_follower fan pose and hold goals")
p.add_argument("--start-settled", action="store_true", help="with fan-recovery PPO, hold the ball for one second before handover")
p.add_argument("--manual-push", action="store_true", help="wait for key 1 to push the ball in the five-axis fan viewer")
p.add_argument("--cases", type=Path, help="use the poses and seeds of a fan recovery evaluation JSON in order")
p.add_argument("--show-tray-com", action="store_true", help="mark the tray centre of mass in cyan in the viewer")
a = p.parse_args()

ac = load_controller(a.controller)
ta = ac.train_args if a.rand else {}
fan_recovery = ac.train_args.get("fan_recovery", False)
cases = []
if fan_recovery:
    from sim.fan_recovery import FanRecoveryEnv

    if a.nudge:
        p.error("recovery checkpoints already apply a measured-speed push after rest")
    if a.session_center or a.grip_rot not in (None, 0):
        p.error("recovery checkpoints use recorded four-lobe fan poses")
    if a.cases:
        report = json.loads(a.cases.read_text())
        cases = [row for row in report["rows"] if row["mode"] == "ppo"]
        if not cases:
            p.error("the case report contains no PPO episodes")
    env = FanRecoveryEnv.for_controller(ac, light_model=False, max_steps=float("inf") if a.manual_push else 450)
else:
    if a.start_settled or a.manual_push or a.cases:
        p.error("--start-settled, --manual-push and --cases require a fan-recovery checkpoint")
    if a.grip_rot is None:
        a.grip_rot = 0. if a.session_center else -90.
    env = BalanceEnv(obs_mode="controller", domain_rand=a.rand, light_model=False, grip_rot_deg=a.grip_rot, act_hist=ac.act_hist,  # full visual model so the arm and paddle are drawn
                     session_center=a.session_center, max_latency=ta.get("max_latency", 2), servo_rand=ta.get("servo_rand", False), ball_noise=ta.get("ball_noise", 0.0))

def reset_episode(index):
    options = {"start_settled": a.start_settled, "automatic_push": not a.manual_push}
    seed = a.seed + index
    if cases:
        case = cases[index % len(cases)]
        seed = case["seed"]
        options.update(model=case["model"], pose=case["pose"], direction=np.radians(case["angle_deg"]),
                       speed=case["speed_mm_s"] / 1000)
    obs, _ = env.reset(seed=seed, options=options)
    if a.latency is not None:
        env._action_delay = a.latency
        env._delay_buf = [np.zeros(5)] * a.latency
    return obs


index = 0
obs = reset_episode(index)
print(f"loaded {a.controller}; randomization {'on' if a.rand else 'off'}; latency {env._action_delay}")
rng = np.random.default_rng(a.seed)
push_rng = np.random.default_rng()
keys = SimpleQueue()
with mujoco.viewer.launch_passive(env.m, env.d, key_callback=keys.put if fan_recovery else None,
                                 show_left_ui=not fan_recovery, show_right_ui=not fan_recovery) as v:
    v.cam.lookat[:] = [0.41, 0.0, 0.30]; v.cam.distance = 0.9; v.cam.azimuth = 150; v.cam.elevation = -25
    if fan_recovery:
        v.cam.lookat[:] = env.blade_frame()[0] + np.array([-.044, 0, -.024])
        v.cam.distance, v.cam.azimuth, v.cam.elevation = .53, 145, -42
    if a.show_tray_com:
        tray_body = env.m.body("tray_paddle" if env.tray == "fan" else "paddle").id
        with v.lock():
            marker = v.user_scn.geoms[0]
            mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.003),
                                env.d.xipos[tray_body], np.eye(3).ravel(), np.array([0, 1, 1, 1]))
            v.user_scn.ngeom = 1
            v.cam.lookat[:] = env.d.xipos[tray_body]
            v.cam.distance = 0.68
            v.cam.elevation = -38
    last_nudge = time.time(); episodes = successes = 0
    paused = False
    push_count = 0
    push_label = ""
    waiting = a.manual_push and a.start_settled
    ended = False
    while v.is_running():
        t0 = time.time()
        while not keys.empty():
            key = keys.get()
            if key in (glfw.KEY_R, glfw.KEY_N) or (ended and key in (glfw.KEY_1, glfw.KEY_KP_1)):
                index += int(key == glfw.KEY_N)
                obs = reset_episode(index)
                push_count, push_label = 0, ""
                ended = paused = False
                waiting = a.manual_push and a.start_settled
            if key in (glfw.KEY_1, glfw.KEY_KP_1):
                angle = push_rng.uniform(0, 2 * np.pi)
                speed = push_rng.uniform(0.035, 0.062)
                env.manual_push(angle, speed)
                push_count += 1
                push_label = f"#{push_count}   {np.degrees(angle):.0f} deg   {speed*1000:.0f} mm/s"
                print(f"Manual push {push_label} at {env.t / 30:.2f} s", flush=True)
                paused = waiting = False
            elif key == glfw.KEY_P:
                paused = not paused
        te = tr = False
        if not (paused or waiting or ended):
            obs, _, te, tr, info = env.step(controller_action(ac, obs))
            if fan_recovery and not push_count and info.get("push_tick") == env.t - 1:
                print(f"gentle push after rest at {env.t / 30:.2f} s", flush=True)
        if a.nudge and time.time() - last_nudge > a.nudge:
            ang = rng.uniform(0, 2 * np.pi); env.d.qvel[env.ball_vadr:env.ball_vadr + 2] += 0.25 * np.array([np.cos(ang), np.sin(ang)]); last_nudge = time.time()
        if a.show_tray_com:
            with v.lock():
                marker.pos[:] = env.d.xipos[tray_body]
        if fan_recovery:
            if ended or te:
                phase = "Trial ended - R to restart"
            elif waiting:
                phase = "Ready - press 1"
            elif paused:
                phase = "Paused"
            elif env.trial.recovered:
                phase = "Returned and settled"
            elif env.trial.pushed:
                phase = "After push"
            else:
                phase = "Balancing"
            case_label = f"{index % len(cases) + 1} / {len(cases)}" if cases else str(index + 1)
            radius = 1000 * np.linalg.norm(env.ball_in_blade()[:2])
            v.set_texts((mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         "Five-axis PPO\nCase\nBall to centre (goal <= 10 mm)\nLast manual push\nPhase\n1 push   /   P pause   /   R replay   /   N next",
                         f"\n{case_label}\n{radius:.1f} mm\n{push_label or '-'}\n{phase}"))
        v.sync()
        if te or tr:
            episodes += 1; successes += int(info["is_success"])
            print(f"episode {episodes}: {'success' if info['is_success'] else 'FAILED'} (len {env.t}, final dist {info['dist']*1000:.1f} mm) | {successes}/{episodes}")
            if a.manual_push:
                ended = True
            else:
                index += 1
                obs = reset_episode(index)
                push_count, push_label = 0, ""
        time.sleep(max(0, env.n_substeps * env.m.opt.timestep - (time.time() - t0)))
