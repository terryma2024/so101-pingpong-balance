"""SO101 two-wrist retention task with measured servo response and delayed ball observations."""

import json
from collections import deque
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from gymnasium import spaces

from sim.env import BalanceEnv, follower_angles
from sim.fan_tray import BALL_STOP_RADIUS_MM as RETENTION_GUARD_RADIUS_MM
from sim.fan_tray import THICKNESS
from sim.retention_contact import Contact
from sim.retention_surface import fan_spec, measured_profile, set_shape, surface_height

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments/2026-11-28-tilt"
HZ = 30
COUNT = np.deg2rad(360 / 4095)
HISTORY = 18
OBS_DIM = 12 + 2 * HISTORY
GROUPS = ("nominal", "repeatability", "warp", "slippery", "combined")


@lru_cache
def calibration():
    motors = json.loads(
        (ROOT / "experiments/2026-12-02-retention/wrist-refit.json").read_text()
    )["parameters"]
    with np.load(DATA / "nov30-height-correction.npz") as z:
        handle, tip, left, right = z["height_handle_tip_left_right_mm"]
        grade = np.degrees(np.arctan2([right - left, tip - handle], z["span_mm"]))
        reference = z["base_deg"]
    poses = []
    for name in (
        "nov30-middle-visual-empty",
        "nov30-countergrade-empty",
        "nov30-direct-extended-empty",
        "nov30-direct-empty",
    ):
        with np.load(DATA / (name + ".npz")) as z:
            for i, k in enumerate(np.unique(z["sequence"])):
                j = np.flatnonzero(z["sequence"] == k)[0]
                poses.append((z["start_pose"][i], np.array([z["present"][j], 2344])))
    cameras = []
    for name in ("nov30-right-return-real", "nov30-direct-right-real"):
        with np.load(DATA / (name + ".npz")) as z:
            # Unmoving real ball, using only the read-only prefix.
            take = z["phase"] == "baseline"
            received, frame, xy = (
                z["host_s"][take],
                z["frame_host_s"][take],
                z["xy_mm"][take],
            )
            fresh = np.r_[True, np.diff(frame) > 0] & np.isfinite(xy).all(axis=1)
            received, frame, xy = received[fresh], frame[fresh], xy[fresh]
            cameras.append(
                (
                    np.diff(received),
                    received[1:] - frame[1:] + 0.04,
                    xy[1:] - np.median(xy, axis=0),
                )
            )
    return (
        np.array([motors["roll"], motors["pitch"]]).T,
        grade,
        reference,
        poses,
        cameras,
    )


def moving_roll_target(encoder, plateau, goal, pars, follow):
    pos, neg, sp, sn, _ = pars
    gap = goal - plateau
    travel = plateau - encoder
    up = (gap >= pos) | ((travel > follow) & (gap > sp))
    down = (gap <= -neg) | ((travel < -follow) & (gap < -sn))
    return np.where(up, goal - sp, np.where(down, goal + sn, plateau))


class RetentionEnv(BalanceEnv):
    goal_low = (2076, 2314)
    goal_high = (2106, 2354)

    @staticmethod
    def _load_model(light, grip_rot_deg, tray, *, measured_mount=False):
        return BalanceEnv._load_model(light, grip_rot_deg, tray, measured_mount=measured_mount, fan_spec=fan_spec())

    def __init__(self, horizon=60.0, measured_domain=False, mirrored_profiles=False):
        super().__init__(tray="fan", wrist_model="my_follower", measured_mount=True)
        self.measured_domain = measured_domain
        self.mirrored_profiles = mirrored_profiles
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.horizon = horizon
        self.curriculum = 1.0
        m = self.m
        self.curved = np.array(
            [
                i
                for i in range(m.ngeom)
                if (m.geom(i).name or "").startswith("tray_rim_")
            ]
            + [m.geom("tray_relief").id]
        )
        self.flat = np.array(self.contact_geoms)
        self.ids = np.r_[self.flat, self.curved, self.ball_geom]
        m.geom_condim[self.ids] = 6
        # Command the measured trajectory as in kinematic_replay; ball and contacts remain dynamic.
        m.dof_armature[: self.ball_vadr] = 1e4
        # Tight tolerance resolves millinewton contacts beside prescribed high-inertia joints.
        m.opt.tolerance = 1e-14
        mujoco.mj_setConst(m, self.d)
        self.base = m.body("base").id
        self.base_quat = m.body_quat[self.base].copy()
        self.twist = np.zeros(6)
        self.motor, self.base_grade, self.ref_pose, self.poses, self.cameras = (
            calibration()
        )
        self._action_delay = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opt = options or {}
        self.contact_update_substeps = opt.get("contact_update_substeps", 4)
        if not isinstance(
            self.contact_update_substeps, (int, np.integer)
        ) or self.contact_update_substeps not in (1, 2, 4):
            raise ValueError("contact update interval must be 1, 2, or 4 substeps")
        rng, m, d = self.rng, self.m, self.d
        groups = (
            ("nominal", "repeatability")
            if self.curriculum < 0.12 and not self.measured_domain
            else GROUPS
        )
        group = opt.get("group") or rng.choice(groups)
        if group not in GROUPS:
            raise ValueError(group)
        self.group = group
        error = group in ("repeatability", "combined")
        curved = group in ("warp", "combined")
        slippery = group in ("slippery", "combined")
        pose, raw = self.poses[int(rng.integers(len(self.poses)))]
        if not error:
            pose, raw = self.poses[0]
        pose = np.asarray(opt.get("joints_deg", pose))
        raw = np.asarray(opt.get("start_counts", raw))
        self.start = raw.copy()
        roll_gain = float(opt.get("roll_angle_gain", 1.0))
        if not np.isfinite(roll_gain) or roll_gain <= 0:
            raise ValueError("expected a finite positive roll angle gain")
        # Optical sweeps constrain surface rotation per encoder count, independently
        # of register deadband and readback. Both axes retain their original guards.
        self.wrist_radians_per_count = COUNT * np.array([roll_gain, 1.0])
        self.enc = raw.astype(float)
        self.plateau = self.enc.copy()
        self.roll_follow = opt.get("roll_follow_counts")
        if self.roll_follow is not None and not (
            np.isfinite(self.roll_follow) and self.roll_follow >= 0
        ):
            raise ValueError("invalid roll continuation threshold")
        self.goal = np.array(opt.get("hold_counts", [2093, 2319]), dtype=int)
        roll_delay = opt.get("roll_delay_ticks", 0)
        if not isinstance(roll_delay, (int, np.integer)) or roll_delay not in (0, 1, 2):
            raise ValueError("expected roll lag of zero, one or two ticks")
        self.roll_queue = deque([int(self.goal[0])] * roll_delay)
        self.pars = self.motor.copy()
        if "roll_motor_fit" in opt:
            fit = np.asarray(opt["roll_motor_fit"], dtype=float)
            if (
                fit.shape != (5,)
                or not np.isfinite(fit).all()
                or np.any(fit[:2] <= fit[2:4])
                or np.any(fit[2:4] < 0)
                or not 0 < fit[4] <= 1
            ):
                raise ValueError("invalid roll breakaway, slack or rate")
            self.pars[:, 0] = fit
        if error:
            # Residual variations bracket historical roll/pitch fits; fixed throughout this placement.
            self.pars[:2] += rng.integers(-1, 2, (2, 2))
            self.pars[4] *= rng.uniform(0.83, 1.15, 2)
        if opt.get("settled_hold", False):
            gap = self.goal - self.enc
            self.pars[0] = np.maximum(self.pars[0], gap + 1)
            self.pars[1] = np.maximum(self.pars[1], 1 - gap)
        self.pars[4] *= opt.get("motor_rate_factor", 1.0)
        dq = pose - self.ref_pose
        self.pose_grade = self.base_grade + [dq[4], -sum(dq[1:4])]
        grade = self.pose_grade.copy()
        grade += rng.uniform(-0.35, 0.35, 2) if error else np.zeros(2)
        self.profile = opt.get("profile")
        self.profile_scale = float(opt.get("profile_scale", 1.0))
        if self.measured_domain and "profile" not in opt:
            if curved:
                self.profile = rng.choice(["tip-low", "right-low", None])
                self.profile_scale = rng.uniform(0.45, 1.0)
            # Other observed setup inclinations remain possible with a planar centre.
            elif rng.random() < 0.45:
                grade += [0.0, -rng.uniform(0.55, 1.05)]
        self.flip = (
            -1 if self.mirrored_profiles and self.profile and rng.random() < 0.5 else 1
        )
        if self.profile:
            measured_grade, _ = measured_profile(self.profile, 0.0, 0.0)
            measured_grade[0] *= self.flip
            grade += self.profile_scale * (measured_grade - np.array([0.0, -0.28]))
        self.grade = np.array(opt.get("grade_deg", grade), dtype=float)
        self.grade[0] += opt.get("lateral_grade_offset", 0.0)
        self.contact_model = Contact(
            rng.uniform(0.04, 0.065) if slippery else rng.uniform(0.08, 0.16),
            rng.uniform(0.00030, 0.00035)
            if slippery
            else rng.uniform(0.00035, 0.00040),
            0.0008,
        )
        self.contact_model = opt.get("contact", self.contact_model)
        amp = rng.choice([-1, 1]) * rng.uniform(0.00015, 0.00075) if curved else 0.0
        self.shape = tuple(
            opt.get("shape", (amp, rng.uniform(-np.pi, np.pi), rng.uniform(-0.3, 1.0)))
        )
        # The ruler constrains the outer tilt independently of interior relief.
        relief_scale = self.profile_scale * float(opt.get("profile_relief_factor", 1.0))
        center_offset = float(opt.get("center_offset_m", 0.0))
        chord_fraction = float(opt.get("chord_fraction", 0.0))
        interior_tilt = opt.get("interior_tilt_m")
        local_relief = opt.get("local_relief_m")
        set_shape(
            m,
            self.flat,
            self.curved,
            *self.shape,
            self.profile,
            relief_scale,
            self.flip,
            chord_fraction,
            center_offset,
            interior_tilt,
            local_relief,
        )
        self.support_ids = set(
            self.curved
            if self.shape[0]
            or self.profile
            or center_offset
            or np.any(interior_tilt)
            or np.any(local_relief)
            else self.flat
        )
        m.geom_friction[self.ids, 0] = self.contact_model.sliding
        m.body_quat[self.base] = self.base_quat
        mujoco.mj_resetData(m, d)
        self.q0 = follower_angles(pose)
        d.qpos[self.q_adr] = self.q0
        d.ctrl[self.act_ids] = self.q0
        mujoco.mj_forward(m, d)
        c, n, u, w = self.blade_frame()
        basis = np.column_stack((u, w, n))
        sr, st = np.sin(np.deg2rad(self.grade))
        desired_up = basis @ [sr, st, np.sqrt(1 - sr * sr - st * st)]
        # Shortest rotation taking the desired 'up' vector of the measured pose to world Z.
        align = np.r_[1 + desired_up[2], np.cross(desired_up, [0, 0, 1])]
        align /= np.linalg.norm(align)
        mujoco.mju_mulQuat(m.body_quat[self.base], align, self.base_quat)
        mujoco.mj_forward(m, d)
        c, n, u, w = self.blade_frame()
        direction = rng.uniform(-np.pi, np.pi)
        radius = rng.uniform(0, 5) if rng.random() < 0.5 else rng.uniform(5, 23)
        start = np.asarray(
            opt.get(
                "start_mm", radius * np.array([np.cos(direction), np.sin(direction)])
            )
        )
        vdir = rng.integers(8) * np.pi / 4
        speed = rng.uniform(10, 62) if rng.random() < 0.5 else 0.0
        v = np.asarray(
            opt.get("velocity_mm_s", speed * np.array([np.cos(vdir), np.sin(vdir)]))
        )
        self.initial_xy, self.initial_v = start.copy(), v.copy()
        dh = surface_height(
            *(start / 1000), *self.shape, center_offset, interior_tilt, local_relief
        )
        if self.profile:
            dh += (
                relief_scale
                * measured_profile(
                    self.profile,
                    start[0] * self.flip / 1000,
                    start[1] / 1000,
                    chord_fraction,
                )[1]
            )
        p, b = self.ball_qadr, self.ball_vadr
        d.qpos[p : p + 3] = (
            c
            + start[0] / 1000 * u
            + start[1] / 1000 * w
            + n * (self.ball_radius + THICKNESS / 2 + dh)
        )
        d.qpos[p + 3 : p + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[:] = 0
        d.qvel[b : b + 3] = (v[0] * u + v[1] * w) / 1000
        spin_ratio = opt.get("spin_ratio", rng.uniform(0, 1))
        if "spin_local_rad_s" in opt:
            omega = np.asarray(opt["spin_local_rad_s"], dtype=float)
            if (
                "spin_ratio" in opt
                or omega.shape != (3,)
                or not np.isfinite(omega).all()
            ):
                raise ValueError(
                    "supply either spin_ratio or three finite local angular velocities"
                )
            # The ball free joint starts at identity. Rotate tray-frame angular velocity
            # into world coordinates before assigning its free-joint angular degrees of freedom.
            d.qvel[b + 3 : b + 6] = np.column_stack([u, w, n]) @ omega
        else:
            d.qvel[b + 3 : b + 6] = (
                spin_ratio * np.cross(n, d.qvel[b : b + 3]) / self.ball_radius
            )
        mujoco.mj_forward(m, d)
        self.patch = opt.get("slip_patch")
        self.patch_crossed = False
        self.nudge = opt.get("nudge")
        self.nudge_spin_ratio = float(opt.get("nudge_spin_ratio", 1.0))
        if not 0 <= self.nudge_spin_ratio <= 1:
            raise ValueError("nudge_spin_ratio must be between zero and one")
        self.nudge_state = None
        self.occlusion = opt.get("occlusion")
        self.first_true_guard = self.stop_time = None
        self.hold_reason = (
            "launch_window"
            if np.any(self.goal < self.goal_low) or np.any(self.goal > self.goal_high)
            else None
        )
        self.guard_s = self.fall_s = None
        self.last_support = self.last_contact_xy = None
        curriculum_horizon = (
            10.0
            if self.curriculum < 0.12
            else 30.0
            if self.curriculum < 0.30
            else self.horizon
        )
        self.horizon_s = float(opt.get("horizon", curriculum_horizon))
        self.actions = deque([np.zeros(2)] * HISTORY, maxlen=HISTORY)
        self.truth = deque([start.copy()] * 16, maxlen=16)
        self.samples = deque(maxlen=12)
        self.camera = self.cameras[int(rng.integers(len(self.cameras)))]
        self.frame = int(rng.integers(len(self.camera[0])))
        self.next_frame = 0.0
        self.est_v = np.zeros(2)
        self.tick = 0
        self._observe()
        if self.hold_reason is not None:
            self.stop_time = 0.0
        return self.obs(), {}

    def _observe(self):
        now = self.tick / HZ
        periods, delays, noise = self.camera
        if self.occlusion and self.occlusion[0] <= now < self.occlusion[1]:
            self.hold_reason = self.hold_reason or "missing"
            self.next_frame = now + 1 / HZ
            return
        if now + 1e-10 >= self.next_frame:
            i = self.frame % len(periods)
            stamp = self.next_frame - delays[i]
            lag = np.clip((now - stamp) * HZ, 0, len(self.truth) - 1)
            left = int(lag)
            a = self.truth[-1 - left]
            b = self.truth[max(-len(self.truth), -2 - left)]
            xy = a + (lag - left) * (b - a) + noise[i]
            if not self.samples or stamp > self.samples[-1][0]:
                self.samples.append((stamp, xy))
                while len(self.samples) > 1 and self.samples[0][0] < stamp - 0.24:
                    self.samples.popleft()
                if len(self.samples) >= 3 and stamp - self.samples[0][0] >= 0.12:
                    times = np.array([s for s, _ in self.samples])
                    dt = times - times.mean()
                    self.est_v = dt @ np.stack([p for _, p in self.samples]) / (dt @ dt)
                if self.guard_s is None and np.linalg.norm(xy) >= RETENTION_GUARD_RADIUS_MM:
                    self.guard_s = now
                    self.hold_reason = self.hold_reason or "position"
            self.frame += 1
            self.next_frame += periods[i]
        if self.hold_reason is None and now - self.samples[-1][0] > 0.25:
            self.hold_reason = "stale"

    def obs(self):
        stamp, xy = self.samples[-1] if self.samples else (-0.25, np.zeros(2))
        return np.concatenate(
            (
                xy / 40,
                self.est_v / 80,
                (np.rint(self.enc) - self.start) / 12,
                (self.goal - self.start) / 32,
                [self.tick / HZ - stamp, float(self.hold_reason is None)],
                (self.start - [2089, 2344]) / 3,
                np.ravel(self.actions),
            )
        ).astype(np.float32)

    def _ball_contacts(self, n):
        d = self.d
        supported = False
        floor = False
        for contact in d.contact:
            if self.ball_geom not in contact.geom:
                continue
            other = contact.geom1 if contact.geom2 == self.ball_geom else contact.geom2
            toward_ball = (
                contact.frame[:3]
                if contact.geom2 == self.ball_geom
                else -contact.frame[:3]
            )
            supported |= other in self.support_ids and toward_ball @ n > 0.1
            floor |= other == self.floor_geom
        return supported, floor

    def _wrist_motion(self, new_goal):
        if self.roll_queue:
            self.roll_queue.append(int(new_goal[0]))
            new_goal = np.array([self.roll_queue.popleft(), new_goal[1]])
        pos, neg, sp, sn, rate = self.pars
        gap = new_goal - self.plateau
        plateau = np.where(
            gap >= pos,
            new_goal - sp,
            np.where(gap <= -neg, new_goal + sn, self.plateau),
        )
        if self.roll_follow is not None:
            plateau[0] = moving_roll_target(
                self.enc[0],
                self.plateau[0],
                new_goal[0],
                self.pars[:, 0],
                self.roll_follow,
            )
        self.plateau = plateau
        return rate * (self.plateau - self.enc)

    def _command_wrist(self, action):
        change = np.rint(2 * np.clip(action, -1, 1)).astype(int)
        if change.shape != (2,):
            raise ValueError("two wrist increments required")
        if self.hold_reason is None and not (
            2078 <= round(self.enc[0]) <= 2104
            and abs(round(self.enc[1]) - self.start[1]) <= 12
        ):
            self.hold_reason = "encoder"
        new_goal = (
            self.goal
            if self.hold_reason
            else np.clip(self.goal + change, self.goal_low, self.goal_high)
        )
        if np.any(np.abs(new_goal - np.rint(self.enc)) > [32, 42]):
            self.hold_reason = self.hold_reason or "tracking"
            new_goal = self.goal
        self.actions.append((new_goal - self.goal) * 0.5)
        self.goal = new_goal
        return self._wrist_motion(new_goal)

    def step(self, action):
        m, d = self.m, self.d
        movement = self._command_wrist(action)
        axes = self.v_adr[[4, 3]]
        d.qpos[self.q_adr] = self.q0
        d.qpos[self.q_adr[[4, 3]]] += self.wrist_radians_per_count * (
            self.enc - self.start
        )
        d.qvel[: self.ball_vadr] = 0
        d.qvel[axes] = movement * self.wrist_radians_per_count * HZ
        self.enc += movement
        start_time = self.tick / HZ
        if self.nudge and self.nudge_state is None and start_time >= self.nudge[0]:
            _, n, u, w = self.blade_frame()
            delta = (u * self.nudge[1] + w * self.nudge[2]) / 1000.0
            pre_speed = np.linalg.norm(self.truth[-1] - self.truth[-7]) * HZ / 6
            self.nudge_state = "stationary" if pre_speed < 2 else "moving"
            d.qvel[self.ball_vadr : self.ball_vadr + 3] += delta
            # Express the angular impulse in the free joint’s local coordinates.
            orientation = d.xmat[self.ball_body].reshape(3, 3)
            d.qvel[self.ball_vadr + 3 : self.ball_vadr + 6] += (
                self.nudge_spin_ratio * (orientation.T @ np.cross(n, delta)) / self.ball_radius
            )
        # Recompute surface-relative ball velocity for rolling resistance during wrist travel.
        # Use individual substeps near the rim and while support is uncertain.
        remaining = self.n_substeps
        while remaining:
            mujoco.mj_forward(m, d)
            c, n, u, w = self.blade_frame()
            rel = d.qpos[self.ball_qadr : self.ball_qadr + 3] - c
            xy = np.array([rel @ u, rel @ w]) * 1000
            mujoco.mj_objectVelocity(
                m, d, mujoco.mjtObj.mjOBJ_SITE, self.face_site, self.twist, 0
            )
            vr = (
                d.qvel[self.ball_vadr : self.ball_vadr + 3]
                - self.twist[3:]
                - np.cross(self.twist[:3], rel)
            )
            self.contact_model.apply(m, self.ids, np.hypot(vr @ u, vr @ w))
            if self.patch:
                px, py, radius, sliding_factor, rolling_factor = self.patch
                distance2 = ((xy[0] - px) ** 2 + (xy[1] - py) ** 2) / radius**2
                self.patch_crossed |= distance2 <= 1.0
                weight = np.exp(-0.5 * distance2)
                m.geom_friction[self.ids, 0] = self.contact_model.sliding * (
                    1 - (1 - sliding_factor) * weight
                )
                m.geom_friction[self.ids, 2] *= 1 - (1 - rolling_factor) * weight
            if self.first_true_guard is None and xy @ xy >= RETENTION_GUARD_RADIUS_MM**2:
                self.first_true_guard = d.time
            supported, floor = self._ball_contacts(n)
            if supported:
                self.last_support = d.time
                self.last_contact_xy = xy
            if floor or rel @ n < -0.023:
                if self.last_support is None:
                    raise RuntimeError(
                        "Released ball never achieved upper surface contact"
                    )
                self.fall_s = self.last_support
                break
            count = (
                1
                if np.linalg.norm(xy) > 80 or not supported
                else min(self.contact_update_substeps, remaining)
            )
            mujoco.mj_step(m, d, nstep=count)
            remaining -= count
        self.tick += 1
        mujoco.mj_forward(m, d)
        u, w, _, _ = self.ball_in_blade()
        self.truth.append(np.array([u, w]) * 1000)
        self._observe()
        if self.hold_reason is not None and self.stop_time is None:
            self.stop_time = (
                start_time
                if self.hold_reason in ("encoder", "tracking")
                else self.tick / HZ
            )
        term = self.fall_s is not None and self.fall_s <= self.horizon_s
        if not term and start_time + 1 / HZ >= self.horizon_s - 1e-8:
            supported, _ = self._ball_contacts(self.blade_frame()[1])
        trunc = (
            not term
            and start_time + 1 / HZ >= self.horizon_s - 1e-8
            and (supported or self.fall_s is not None)
        )
        if self.tick / HZ > self.horizon_s + 2 and not (term or trunc):
            raise RuntimeError("unresolved terminal support")
        # Credit only to the last supported instant once actual loss is confirmed.
        reward = min(self.tick / HZ, self.horizon_s) - min(start_time, self.horizon_s)
        if term:
            reward = min(self.fall_s, self.horizon_s) - min(start_time, self.horizon_s)
        return (
            self.obs(),
            reward,
            term,
            trunc,
            {"is_success": trunc, "fall_s": self.fall_s, "stop": self.hold_reason},
        )
