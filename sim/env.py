"""SO-101 ball-on-paddle balancing in MuJoCo (Gymnasium API).

obs_mode:
    "controller"  flat float32 vector for the PPO controller:
                  [0:4] ball (u, w) / 8 cm, (vu, vw) / 0.5 m/s, in the blade frame
                  [4:9] joint angles - home, / 0.2 rad    [9:14] joint velocities * 0.1    [14:] last act_hist actions, newest first
    "image"       {"image": wrist camera (96x128 RGB)}
Action: 5 joint-angle deltas in [-1, 1] (x action_scale rad), 30 Hz. The gripper stays closed on the paddle.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless GPU rendering

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from perception.velocity import FdVel
from sim import fan_tray

SCENE = Path(__file__).parent.parent / "assets" / "so101" / "scene_balance.xml"
FOLLOWER_MOUNT = SCENE.with_name("my_follower_mount.json")
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# blade level, centre at ~(0.415, 0, 0.297) m, far from all joint limits
HOME_Q = np.array([0.0, -0.65, 0.15, 0.5, -1.52212])


# Estimator position error (cm, measured in sim; / 8 cm = controller units): per-episode bias, slow drift (~60 steps), per-frame jitter
BN_BIAS = np.array([0.3, 1.2]) / 8
BN_OU = np.array([0.15, 0.5]) / 8
BN_WHITE = np.array([0.03, 0.06]) / 8
BN_A = float(np.exp(-1 / 60))


def follower_angles(degrees):
    """Map a my_follower five-axis encoder vector to simulation radians."""
    q = np.deg2rad(degrees)
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError("expected five finite joint angles in degrees")
    q[ARM_JOINTS.index("wrist_roll")] -= np.pi / 2
    return q


class BalanceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        obs_mode: str = "controller",
        image_hw: tuple[int, int] = (96, 128),
        max_steps: int = 300,  # 10 s
        action_scale: float = 0.04,  # rad per step at |a| = 1
        domain_rand: bool = False,
        ball_start_radius: float = 0.02,  # m, ball starts within this distance of the blade centre
        ball_start_speed: float = 0.03,  # m/s, ball starts with a random velocity up to this per axis
        light_model: bool | None = None,  # strip visual-only meshes (default: in controller mode)
        success_radius: float = 0.06,  # m, success = ball within this of the centre at the end
        grip_rot_deg: float = 0.0,  # paddle rotation about the tool axis (real grip: -90, blade edge-on to the camera)
        max_latency: int = 2,  # randomized control latency: 0..max_latency extra steps
        home_penalty: float = 0.0,  # reward -= home_penalty * sum(((q - home) / 20 deg)^2)
        servo_rand: bool = False,  # randomize servo stiffness, damping and force limit
        cam_rand: float = 1.0,  # scale of the camera pose/FOV randomization
        ball_noise: float = 0.0,  # >0: controller sees estimator-like noisy positions + FdVel velocity (1 = measured error)
        act_hist: int = 1,  # past actions in the controller obs (covers commands still in flight under latency)
        seed: int | None = None,
        tray: str | None = None,  # paddle (published baseline) or fan; defaults to SO101_TRAY
        wrist_model: str | None = None,  # nominal or fitted my_follower wrist pitch
        session_center: Path | None = None,  # operator-confirmed real fan pose (.npz)
        residual_tilt_deg: float | None = None,  # per-axis elevation about an initially level face
        session_elbow_bias: bool = False,  # local static fit from measured angle and holding goal
        measured_mount: bool = False,  # 224 mm fan mount and fitted wrist-camera extrinsics
    ):
        assert obs_mode in ("image", "controller")
        self.obs_mode, self.image_hw = obs_mode, image_hw
        self.max_steps, self.action_scale, self.domain_rand = max_steps, action_scale, domain_rand
        self.ball_start_radius, self.ball_start_speed, self.success_radius = ball_start_radius, ball_start_speed, success_radius
        self.max_latency, self.act_hist = max_latency, act_hist
        self.home_penalty, self.servo_rand, self.ball_noise, self.cam_rand = home_penalty, servo_rand, ball_noise, cam_rand
        self._fd = FdVel()
        self._ball_obs = np.zeros(4)
        self._hist = np.zeros((act_hist, 5))
        self.rng = np.random.default_rng(seed)
        if residual_tilt_deg is not None and not 0 <= residual_tilt_deg < 45:
            raise ValueError("residual_tilt_deg must be in [0, 45) degrees")
        if session_elbow_bias and session_center is None:
            raise ValueError("session_elbow_bias requires a measured session_center")
        self.residual_tilt_deg = residual_tilt_deg
        self.session_elbow_bias = session_elbow_bias

        self.tray = os.environ.get("SO101_TRAY", "paddle") if tray is None else tray
        if self.tray not in ("paddle", "fan"):
            raise ValueError(f"Unknown tray {self.tray!r}. Choose 'paddle' or 'fan'.")
        self.grip_rot_deg = grip_rot_deg
        if measured_mount and (self.tray != "fan" or grip_rot_deg != 0):
            raise ValueError("the measured mount requires tray=fan and grip_rot_deg=0")
        # wrist roll compensates the grip rotation, so the blade has the same world pose
        self.home_q = HOME_Q.copy(); self.home_q[4] -= np.deg2rad(grip_rot_deg)
        self.wrist_model = os.environ.get("SO101_WRIST_MODEL", "nominal") if wrist_model is None else wrist_model
        if self.wrist_model not in ("nominal", "my_follower"):
            raise ValueError(f"unknown wrist model {self.wrist_model!r}")
        if self.wrist_model == "my_follower" and self.tray != "fan":
            raise ValueError("the local wrist pitch fit requires the fan tray")
        self.session_hold = None
        if session_center is not None:
            if self.tray != "fan" or grip_rot_deg != 0:
                raise ValueError("a my_follower center requires the local fan mount (tray=fan, grip_rot_deg=0)")
            with np.load(session_center, allow_pickle=False) as z:
                names = z["joint_names"].tolist()
                if sorted(names) != sorted(ARM_JOINTS):
                    raise ValueError("center file must contain the five arm joint names")
                order = [names.index(j) for j in ARM_JOINTS]
                self.home_q = follower_angles(z["home_deg"][order])
                self.session_hold = follower_angles(z["hold_goal_deg"][order])
        self.m = self._load_model(light=(obs_mode == "controller") if light_model is None else light_model, grip_rot_deg=grip_rot_deg, tray=self.tray, measured_mount=measured_mount)
        self.m.opt.timestep = 1.0 / 480.0
        self.n_substeps = 16
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.gravity_strength = np.linalg.norm(m.opt.gravity)
        self.q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.v_adr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.act_ids = np.array([m.actuator(j).id for j in ARM_JOINTS])
        if self.wrist_model == "my_follower":
            # Frozen two-trial empty-fan fit, with the nominal velocity damping.
            pitch = ARM_JOINTS.index("wrist_flex")
            actuator = self.act_ids[pitch]
            m.actuator_gainprm[actuator, 0] = 9.8
            m.actuator_biasprm[actuator, 1] = -9.8
            m.dof_frictionloss[self.v_adr[pitch]] = 0.2320419
        self.grip_act = m.actuator("gripper").id
        self.ball_qadr = m.joint("ball_joint").qposadr[0]
        self.ball_vadr = m.joint("ball_joint").dofadr[0]
        self.ball_body, self.ball_geom = m.body("ball").id, m.geom("ball_geom").id
        self.grip_body = m.body("gripper").id
        if self.tray == "fan":
            self.blade_radius = fan_tray.OUTER_RADIUS
            self.face_site = m.site("tray_fan_center").id
            self.contact_geoms = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("tray_fan_strip_")]
            self.half_thickness = fan_tray.THICKNESS / 2
        else:
            self.blade_geom = m.geom("paddle_blade").id
            self.blade_radius = float(m.geom_size[self.blade_geom][0])
            self.contact_geoms = [self.blade_geom]
            self.half_thickness = float(m.geom_size[self.blade_geom][1])
        self.floor_geom = m.geom("floor").id
        self.cam_id = m.camera("wrist").id
        if measured_mount:
            mount = json.loads(FOLLOWER_MOUNT.read_text())
            # Handle to tip is the negative gripper Z direction.
            m.body("tray_paddle").pos[2] -= mount["handle_to_tip_translation_m"]
            m.cam_pos[self.cam_id] = mount["gripper_camera_position_m"]
            m.cam_quat[self.cam_id] = mount["gripper_camera_quaternion_wxyz"]
            m.cam_fovy[self.cam_id] = mount["fixed_fovy_deg"]
            mujoco.mj_setConst(m, self.d)
        self.position_unit = 0.08  # published controller, estimator and FdVel use 8 cm
        self.ball_radius = float(m.geom_size[self.ball_geom][0])
        jids = [m.joint(j).id for j in ARM_JOINTS]
        self.q_lo, self.q_hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()
        self._nominal = dict(
            cam_pos=m.cam_pos[self.cam_id].copy(), cam_quat=m.cam_quat[self.cam_id].copy(), cam_fovy=float(m.cam_fovy[self.cam_id]),
            ball_rgba=m.geom_rgba[self.ball_geom].copy(), ball_mass=float(m.body_mass[self.ball_body]),
            ball_inertia=m.body_inertia[self.ball_body].copy(), ball_fric=m.geom_friction[self.ball_geom].copy(),
            blade_fric=m.geom_friction[self.contact_geoms].copy(), headlight=m.vis.headlight.diffuse.copy(),
            ambient=m.vis.headlight.ambient.copy(),
            gain=m.actuator_gainprm[self.act_ids, 0].copy(), bias=m.actuator_biasprm[self.act_ids, :3].copy(), frc=m.actuator_forcerange[self.act_ids].copy(),
        )
        self._renderer = None

        h, w = image_hw
        if obs_mode == "controller":
            self.observation_space = spaces.Box(-np.inf, np.inf, (14 + 5 * act_hist,), np.float32)
        else:
            self.observation_space = spaces.Dict({"image": spaces.Box(0, 255, (h, w, 3), np.uint8)})
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)

        self._q_target = self.home_q.copy()
        self._prev_action = np.zeros(5)
        self._delay_buf: list[np.ndarray] = []
        self._action_delay = 0
        self._img_aug = (1.0, 0.0, 0.0)
        self.t = 0

    @staticmethod
    def _load_model(light: bool, grip_rot_deg: float = 0.0, tray: str = "paddle", *, fan_spec=None, measured_mount=False):
        """light=True drops visual-only geoms, meshes, materials and textures (~15 MB less per env; collision geometry is untouched)."""
        if not light and grip_rot_deg == 0.0 and tray == "paddle":
            return mujoco.MjModel.from_xml_path(str(SCENE))
        spec = mujoco.MjSpec.from_file(str(SCENE))
        if measured_mount:
            # The fitted fan and optical extrinsics use a fan-aligned tool frame.
            # The physical gripper assembly is clocked +90 degrees in that frame.
            gripper = spec.body("gripper")
            quarter_turn = np.array([2**-0.5, 0.0, 0.0, 2**-0.5])
            for part in [*gripper.geoms, *gripper.sites, spec.body("moving_jaw_so101_v1"),
                         spec.body("wrist_camera_mount")]:
                x, y, z = part.pos
                part.pos = [-y, x, z]
                quat = np.empty(4)
                mujoco.mju_mulQuat(quat, quarter_turn, part.quat)
                part.quat = quat
            x, y, z = gripper.ipos
            gripper.ipos = [-y, x, z]
            # XML supplies the symmetric inertia tensor as xx yy zz xy xz yz.
            xx, yy, zz, xy, xz, yz = gripper.fullinertia
            gripper.fullinertia = [yy, xx, zz, -xy, -yz, xz]
        if tray == "fan":
            spec.delete(spec.body("paddle"))
            fan = fan_spec if fan_spec is not None else mujoco.MjSpec.from_file(str(fan_tray.MODEL))
            spec.attach(fan, frame=spec.body("gripper").add_frame(), prefix="tray_")
            ball = spec.body("ball")
            ball.inertia = np.asarray(ball.inertia) * (fan_tray.BALL_MASS / ball.mass)
            ball.mass = fan_tray.BALL_MASS
        if grip_rot_deg != 0.0:  # rotate the paddle about the gripper z (tool) axis
            h = np.deg2rad(grip_rot_deg) / 2
            spec.body("tray_paddle" if tray == "fan" else "paddle").quat = [np.cos(h), 0.0, 0.0, np.sin(h)]
        if not light:
            return spec.compile()
        for g in [g for g in spec.geoms if g.contype == 0 and g.conaffinity == 0 and g.group != 3]:
            spec.delete(g)
        used = {g.meshname for g in spec.geoms if g.meshname}
        for mesh in [x for x in spec.meshes if x.name not in used]:
            spec.delete(mesh)
        for g in spec.geoms:
            g.material = ""
        for mat in list(spec.materials):
            spec.delete(mat)
        for tex in [t for t in spec.textures if t.name != "skybox"]:
            spec.delete(tex)
        return spec.compile()

    def blade_frame(self):
        """Blade centre, normal, and in-plane axes u (paddle width) and w (along the tool axis)."""
        d = self.d
        if self.tray == "fan":
            c = d.site_xpos[self.face_site].copy()
            n = d.site_xmat[self.face_site].reshape(3, 3)[:, 2].copy()
        else:
            c = d.geom_xpos[self.blade_geom].copy()
            n = d.geom_xmat[self.blade_geom].reshape(3, 3)[:, 2].copy()
        g = d.xmat[self.grip_body].reshape(3, 3)
        th = np.deg2rad(self.grip_rot_deg)  # paddle width axis = gripper x rotated by the grip angle
        return c, n, g @ np.array([np.cos(th), np.sin(th), 0.0]), -g[:, 2].copy()

    def ball_in_blade(self):
        """Ball offset in the blade plane (u, w), height above it h, and speed, in m and m/s."""
        c, n, u, w = self.blade_frame()
        rel = self.d.xpos[self.ball_body] - c
        vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3]
        return float(rel @ u), float(rel @ w), float(rel @ n), float(np.linalg.norm(vel))

    def _randomize(self):
        m, n, r = self.m, self._nominal, self.rng
        # camera mount pose and FOV
        k = self.cam_rand
        m.cam_pos[self.cam_id] = n["cam_pos"] + r.uniform(-0.004, 0.004, 3) * k
        dq = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, r.normal(size=3) / 1.0, np.deg2rad(r.uniform(0, 2.5) * k))
        mujoco.mju_mulQuat(m.cam_quat[self.cam_id], n["cam_quat"], dq)
        m.cam_fovy[self.cam_id] = n["cam_fovy"] + r.uniform(-4, 4) * k
        # ball colour, mass, friction; blade friction
        rgba = n["ball_rgba"].copy(); rgba[:3] = np.clip(rgba[:3] * r.uniform(0.75, 1.1, 3), 0, 1); m.geom_rgba[self.ball_geom] = rgba
        s = r.uniform(0.85, 1.2)
        m.body_mass[self.ball_body] = n["ball_mass"] * s; m.body_inertia[self.ball_body] = n["ball_inertia"] * s
        m.geom_friction[self.ball_geom] = n["ball_fric"] * np.array([r.uniform(0.6, 1.4), 1, 1])
        m.geom_friction[self.contact_geoms] = n["blade_fric"] * np.array([r.uniform(0.6, 1.4), 1, 1])
        m.vis.headlight.diffuse[:] = n["headlight"] * r.uniform(0.5, 1.3)
        m.vis.headlight.ambient[:] = n["ambient"] * r.uniform(0.5, 1.5)
        # control latency, servos, image contrast/brightness/noise
        self._action_delay = int(r.integers(0, self.max_latency + 1))
        if self.servo_rand:  # per joint: stiffness x0.03-1 (log-uniform), damping x0.3-1.5, force limit x0.6-1
            kp = n["gain"] * np.exp(r.uniform(np.log(0.03), 0.0, 5)); kv = -n["bias"][:, 2] * r.uniform(0.3, 1.5, 5)
            m.actuator_gainprm[self.act_ids, 0] = kp; m.actuator_biasprm[self.act_ids, 1] = -kp; m.actuator_biasprm[self.act_ids, 2] = -kv
            m.actuator_forcerange[self.act_ids] = n["frc"] * r.uniform(0.6, 1.0, (5, 1))
        self._img_aug = (r.uniform(0.8, 1.2), r.uniform(-15, 15), r.uniform(0, 4))
        # paddle body colour: black to bare wood
        mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "paddle_black_mat")
        if mid >= 0:
            wood = np.array([0.62, 0.40, 0.22]) * r.uniform(0.7, 1.15, 3)
            dark = r.uniform(0.02, 0.12, 3)
            m.mat_rgba[mid, :3] = np.clip(dark + r.uniform(0, 1) * (wood - dark), 0, 1)
        self._randomize_background()

    def _randomize_background(self):
        """Random floor (plain / checker / wood-like) and sky gradient, so the camera cannot rely on the sim background."""
        m, r = self.m, self.rng
        if m.ntex < 2:
            return
        import colorsys, cv2

        def colour():  # any hue, mostly muted
            return np.array(colorsys.hsv_to_rgb(r.uniform(), r.uniform(0, 0.7), r.uniform(0.2, 0.95)))

        def noise(h, w, cells):
            g = r.uniform(-1, 1, (cells, cells)).astype(np.float32)
            return cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]

        gid = 1  # floor texture
        h, w = int(m.tex_height[gid]), int(m.tex_width[gid])
        c1, c2 = colour(), colour()
        if r.uniform() < 0.5:  # low-contrast surface
            c2 = np.clip(c1 + r.uniform(-0.12, 0.12, 3), 0, 1)
        style = r.choice(["plain", "checker", "wood"], p=[0.35, 0.35, 0.30])
        yy, xx = np.mgrid[0:h, 0:w]
        if style == "plain":
            mix = np.zeros((h, w, 1), np.float32)
        elif style == "checker":
            n = int(r.integers(2, 17))
            mix = (((yy * n // h) + (xx * n // w)) % 2).astype(np.float32)[..., None]
        else:
            f, ph = r.uniform(3, 25), r.uniform(0, 6.28)
            mix = (0.5 + 0.5 * np.sin(2 * np.pi * f * (xx if r.uniform() < 0.5 else yy) / w + ph + 2 * noise(h, w, 6)[..., 0]))[..., None].astype(np.float32)
        img = c1 * (1 - mix) + c2 * mix
        img = img * (1 + r.uniform(0, 0.1) * noise(h, w, int(r.integers(4, 24))))
        adr = int(m.tex_adr[gid])
        m.tex_data[adr:adr + h * w * 3] = (np.clip(img, 0, 1) * 255).astype(np.uint8).reshape(-1)
        mid = int(m.geom_matid[self.floor_geom])
        m.mat_reflectance[mid] = r.uniform(0, 0.25)
        m.mat_texrepeat[mid] = r.uniform(1, 8, 2)
        # sky gradient
        sh, sw = int(m.tex_height[0]), int(m.tex_width[0])
        top, bot = colour(), colour()
        t = np.tile(np.linspace(0, 1, sw, dtype=np.float32)[:, None], (sh // sw, 1))[..., None]
        sky = top * (1 - t) + bot * t
        m.tex_data[0:sh * sw * 3] = (np.clip(np.broadcast_to(sky, (sh, sw, 3)), 0, 1) * 255).astype(np.uint8).reshape(-1)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(m, *self.image_hw)
        for tid in (0, gid):
            mujoco.mjr_uploadTexture(m, self._renderer._mjr_context, tid)

    def reset(self, *, seed=None, options=None):
        """Optional initial_q and hold_target are five joint angles in simulation radians."""
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.domain_rand:
            self._randomize()
        m, d, r = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)
        options = options or {}
        if self.session_hold is not None:
            q0 = np.asarray(options.get("initial_q", self.home_q), dtype=float)
            hold = np.asarray(options.get("hold_target", self.session_hold), dtype=float)
        else:
            q0 = (np.asarray(options["initial_q"], dtype=float) if "initial_q" in options
                  else self.home_q + r.uniform(-0.03, 0.03, 5))
            hold = np.asarray(options.get("hold_target", q0), dtype=float)
        for name, angles in (("initial_q", q0), ("hold_target", hold)):
            if angles.shape != (5,) or not np.all((self.q_lo <= angles) & (angles <= self.q_hi)):
                raise ValueError(f"{name} must contain five finite angles within the joint limits")
        d.qpos[self.q_adr] = q0
        self._q_target = hold.copy()
        d.ctrl[self.act_ids] = hold
        d.ctrl[self.grip_act] = 0.0
        if self.session_elbow_bias:
            elbow = ARM_JOINTS.index("elbow_flex")
            aid = self.act_ids[elbow]
            m.actuator_biasprm[aid, 0] = m.actuator_gainprm[aid, 0] * (q0[elbow] - hold[elbow])
        mujoco.mj_forward(m, d)
        # ball near the blade centre, 3 mm above the surface
        c, n, u, w = self.blade_frame()
        ang, rad = r.uniform(0, 2 * np.pi), self.ball_start_radius * np.sqrt(r.uniform())
        pos = c + n * (self.half_thickness + self.ball_radius + 0.003) + u * rad * np.cos(ang) + w * rad * np.sin(ang)
        d.qpos[self.ball_qadr : self.ball_qadr + 3] = pos
        d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = [1, 0, 0, 0]
        d.qvel[self.ball_vadr : self.ball_vadr + 3] = r.uniform(-self.ball_start_speed, self.ball_start_speed, 3)
        if self.residual_tilt_deg is not None:
            # Draw after the ball reset so matched seeds start at the same point.
            signed = r.uniform(-1, 1, size=2) * self.residual_tilt_deg
            if r.random() < .2:
                signed[:] = 0
            su, sw = np.sin(np.deg2rad(signed))
            up = su * u + sw * w + np.sqrt(1 - su**2 - sw**2) * n
            m.opt.gravity[:] = -self.gravity_strength * up
        mujoco.mj_forward(m, d)
        self.t, self._prev_action = 0, np.zeros(5)
        self._hist = np.zeros((self.act_hist, 5))
        self._delay_buf = [np.zeros(5)] * self._action_delay
        if self.ball_noise:
            k = r.uniform(0.5, 1.5) * self.ball_noise
            self._bn = dict(k=k, bias=r.normal(0, 1, 2) * BN_BIAS * k, ou=r.normal(0, 1, 2) * BN_OU * k, gain=1 + r.uniform(-0.1, 0.1, 2) * k)
            self._fd.reset()
            self._noisy_ball()
        return self._obs(), self._info()

    def _set_action_target(self, action):
        a = np.clip(np.asarray(action, np.float64), -1, 1)
        self._delay_buf.append(a)
        a_applied = self._delay_buf.pop(0)
        self._q_target = np.clip(self._q_target + a_applied * self.action_scale, self.q_lo, self.q_hi)
        self.d.ctrl[self.act_ids] = self._q_target
        return a

    def step(self, action):
        a = self._set_action_target(action)
        mujoco.mj_step(self.m, self.d, nstep=self.n_substeps)
        return self._step_result(a)

    def _step_result(self, a):
        self.t += 1

        u, w, h, speed = self.ball_in_blade()
        dist = float(np.hypot(u, w))
        edge = fan_tray.edge_radius(np.arctan2(w, u)) if self.tray == "fan" else self.blade_radius
        # reward (true ball state): near the centre, slow ball, smooth actions
        reward = (1.0 - min(dist / edge, 1.0)) - 0.05 * speed - 0.01 * float(np.sum((a - self._prev_action) ** 2))
        if self.home_penalty:
            reward -= self.home_penalty * float(np.sum(((self.d.qpos[self.q_adr] - self.home_q) / 0.349) ** 2))
        if self.ball_noise:
            self._bn["ou"] = BN_A * self._bn["ou"] + np.sqrt(1 - BN_A ** 2) * self.rng.normal(0, 1, 2) * BN_OU * self._bn["k"]
            self._noisy_ball()
        self._prev_action = a
        self._hist = np.roll(self._hist, 1, axis=0); self._hist[0] = a
        fell = dist > edge - 0.5 * self.ball_radius or h < -0.01 or h > 0.08
        bad = bool(self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or bad)
        if terminated:
            reward -= 5.0
        truncated = self.t >= self.max_steps
        success = bool(truncated and not terminated and dist < self.success_radius)
        return self._obs(), float(reward), terminated, truncated, self._info(dist=dist, fell=bool(fell), bad_qacc=bad, is_success=success)

    def _render(self, data=None):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, *self.image_hw)
        self._renderer.update_scene(self.d if data is None else data, camera=self.cam_id)
        img = self._renderer.render()
        if self.domain_rand:
            c, b, s = self._img_aug
            img = np.clip(img.astype(np.float32) * c + b + self.rng.normal(0, s, img.shape), 0, 255).astype(np.uint8)
        return img

    def _obs(self):
        if self.obs_mode == "controller":
            return self.controller_obs()
        return {"image": self._render()}

    def controller_obs(self):
        """The controller observation (see module docstring). Available in every obs_mode."""
        q = self.d.qpos[self.q_adr] - self.home_q
        qd = self.d.qvel[self.v_adr] * 0.1
        u, w, h, _ = self.ball_in_blade()
        vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3]
        _, _, uu, ww = self.blade_frame()
        ball = np.array([u / self.position_unit, w / self.position_unit, vel @ uu / 0.5, vel @ ww / 0.5])
        if self.ball_noise:
            ball = self._ball_obs
        return np.concatenate([ball, q / 0.2, qd, self._hist.ravel()]).astype(np.float32)

    def _noisy_ball(self):
        """Once per step: noisy ball position + FdVel velocity, cached for controller_obs()."""
        u, w, _, _ = self.ball_in_blade()
        b = self._bn
        p = np.array([u, w]) / self.position_unit * b["gain"] + b["bias"] + b["ou"] + self.rng.normal(0, 1, 2) * BN_WHITE * b["k"]
        self._ball_obs = self._fd.update(p)

    def _info(self, **extra):
        u, w, h, speed = self.ball_in_blade()
        return {"ball_u": u, "ball_w": w, "ball_h": h, "ball_speed": speed, **extra}

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
