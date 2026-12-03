"""CUDA-batched SO101 physics. Batches retain distinct measured poses, surfaces and releases."""

from copy import copy, deepcopy

import mujoco_warp as mjw
import numpy as np
import warp as wp

from sim.retention_env import HZ, RETENTION_GUARD_RADIUS_MM


@wp.kernel
def _nudge(
    velocity: wp.array2d[float],
    body_mat: wp.array2d[wp.mat33],
    site_mat: wp.array2d[wp.mat33],
    grip: int,
    site: int,
    ball: int,
    adr: int,
    radius: float,
    local_deltas: wp.array[wp.vec3],
    spin_ratios: wp.array[float],
):
    w = wp.tid()
    delta = body_mat[w, grip] * local_deltas[w]
    normal = site_mat[w, site] * wp.vec3(0.0, 0.0, 1.0)
    angular = wp.transpose(body_mat[w, ball]) * wp.cross(normal, delta) / radius
    for j in range(3):
        velocity[w, adr + j] += delta[j]
        velocity[w, adr + 3 + j] += spin_ratios[w] * angular[j]


@wp.kernel
def _command(
    q: wp.array2d[float],
    v: wp.array2d[float],
    targets: wp.array2d[float],
    qids: wp.array[int],
    vids: wp.array[int],
    ball_v: int,
):
    w = wp.tid()
    for j in range(ball_v):
        v[w, j] = 0.0
    for i in range(qids.shape[0]):
        q[w, qids[i]] = targets[w, i]
    v[w, vids[0]] = targets[w, qids.shape[0]]
    v[w, vids[1]] = targets[w, qids.shape[0] + 1]


@wp.kernel
def _ball_state(
    q: wp.array2d[float],
    v: wp.array2d[float],
    site_pos: wp.array2d[wp.vec3],
    site_mat: wp.array2d[wp.mat33],
    body_mat: wp.array2d[wp.mat33],
    com: wp.array2d[wp.vec3],
    cvel: wp.array2d[wp.spatial_vector],
    site: int,
    grip: int,
    root: int,
    ball_q: int,
    ball_v: int,
    local_u: wp.vec3,
    contacts: wp.array[wp.vec4],
    patch: wp.array2d[float],
    xyz: wp.array[wp.vec3],
    coefficients: wp.array[wp.vec2],
    visited: wp.array[int],
):
    w = wp.tid()
    center = site_pos[w, site]
    ball = wp.vec3(q[w, ball_q], q[w, ball_q + 1], q[w, ball_q + 2])
    rel = ball - center
    right = body_mat[w, grip] * local_u
    tip = body_mat[w, grip] * wp.vec3(0.0, 0.0, -1.0)
    normal = site_mat[w, site] * wp.vec3(0.0, 0.0, 1.0)
    x = wp.dot(rel, right) * 1000.0
    y = wp.dot(rel, tip) * 1000.0
    xyz[w] = wp.vec3(x, y, wp.dot(rel, normal))
    twist = cvel[w, grip]
    relative = (
        wp.vec3(v[w, ball_v], v[w, ball_v + 1], v[w, ball_v + 2])
        - wp.spatial_bottom(twist)
        - wp.cross(wp.spatial_top(twist), ball - com[w, root])
    )
    vx = wp.dot(relative, right)
    vy = wp.dot(relative, tip)
    contact = contacts[w]
    transition = contact[3]
    roll = contact[1] + (contact[2] - contact[1]) * wp.exp(
        -(vx * vx + vy * vy) / (transition * transition)
    )
    slide = contact[0]
    if patch[w, 2] > 0.0:
        d2 = (
            (x - patch[w, 0]) * (x - patch[w, 0])
            + (y - patch[w, 1]) * (y - patch[w, 1])
        ) / (patch[w, 2] * patch[w, 2])
        weight = wp.exp(-0.5 * d2)
        slide *= 1.0 - (1.0 - patch[w, 3]) * weight
        roll *= 1.0 - (1.0 - patch[w, 4]) * weight
        if d2 <= 1.0:
            visited[w] = 1
    coefficients[w] = wp.vec2(slide, roll)


@wp.kernel
def _set_friction(
    friction: wp.array2d[wp.vec3], ids: wp.array[int], coefficients: wp.array[wp.vec2]
):
    w, i = wp.tid()
    g = ids[i]
    f = coefficients[w]
    friction[w, g] = wp.vec3(f[0], friction[w, g][1], f[1])


@wp.kernel
def _contacts(
    count: wp.array[int],
    pairs: wp.array[wp.vec2i],
    frames: wp.array[wp.mat33],
    world: wp.array[int],
    orientation: wp.array2d[wp.mat33],
    site: int,
    ball: int,
    floor: int,
    support_ids: wp.array[int],
    flags: wp.array2d[int],
):
    i = wp.tid()
    if i >= count[0]:
        return
    g = pairs[i]
    if g[0] != ball and g[1] != ball:
        return
    w = world[i]
    other = g[0]
    sign = 1.0
    if g[0] == ball:
        other = g[1]
        sign = -1.0
    if other == floor:
        wp.atomic_max(flags, w, 1, 1)
    if support_ids[other] != 0:
        n = orientation[w, site] * wp.vec3(0.0, 0.0, 1.0)
        f = frames[i]
        if sign * (f[0, 0] * n[0] + f[0, 1] * n[1] + f[0, 2] * n[2]) > 0.1:
            wp.atomic_max(flags, w, 0, 1)


@wp.kernel
def _record(
    xyz: wp.array[wp.vec3],
    flags: wp.array2d[int],
    status: wp.array2d[int],
    overflow: wp.array[int],
    nacon: wp.array[int],
    capacity: int,
    last_xy: wp.array[wp.vec2],
    loss_xy: wp.array[wp.vec2],
    guard_squared: float,
    advance: int,
):
    w = wp.tid()
    t = status[w, 0]
    p = xyz[w]
    status[w, 5] = status[w, 5] | overflow[w]
    if nacon[0] > capacity:
        status[w, 5] = status[w, 5] | int(mjw.OverflowType.NARROWPHASE)
    if status[w, 3] == 0:
        if p[0] * p[0] + p[1] * p[1] >= guard_squared and status[w, 2] < 0:
            status[w, 2] = t
        if flags[w, 0] != 0:
            status[w, 1] = t
            last_xy[w] = wp.vec2(p[0], p[1])
        if p[2] < -0.023 or flags[w, 1] != 0:
            status[w, 3] = 1
            loss_xy[w] = wp.vec2(p[0], p[1])
    status[w, 4] = flags[w, 0]
    status[w, 0] = t + advance


class WarpRelease:
    """Run compatible releases together, with a separate contact model per world."""

    def __init__(
        self, source, candidates, additional_sources=(), *, certify_pairs=False
    ):
        sources = [source, *additional_sources]
        if candidates < 1 or any(
            s.tick != 0 or s.support_ids != source.support_ids for s in sources
        ):
            raise ValueError("expected fresh releases with the same collider topology")
        lanes = [s for s in sources for _ in range(candidates)]
        size = len(lanes)
        self.device = wp.get_device("cuda:0")
        wp.set_device(self.device)
        self.size = size
        self.source = source
        self.model = mjw.put_model(
            source.m,
            batch_sizes={"geom_friction": size, "body_quat": size, "geom_dataid": size},
        )
        # The retention model has rigid links, position actuators, and no
        # MuJoCo sensors. Its delayed camera consumes tray-frame ball state.
        rigid = certify_pairs and not any(
            (
                source.m.ntendon,
                source.m.nflex,
                source.m.nsensor,
                source.m.neq,
                source.m.opt.enableflags,
                source.m.opt.integrator != 0,
            )
        )
        if rigid:
            # The speculative buffer has a full-capacity retry. Keep overflow
            # flags for validation and report the replay once at batch level.
            self.model.opt.warn_overflow &= ~int(
                mjw.OverflowType.BROADPHASE
                | mjw.OverflowType.NARROWPHASE
                | mjw.OverflowType.NEFC
                | mjw.OverflowType.CCD
            )
        # Dense tessellations can put hundreds of candidate facets under one sphere.
        capacity = getattr(source, "warp_contact_capacity", 64)
        self.data = mjw.put_data(
            source.m,
            source.d,
            nworld=size,
            nconmax=min(capacity, 8) if rigid else capacity,
            njmax=48 if rigid else 384,
        )
        # The default single-precision tolerance leaves measurable drift for this 2.75 g ball.
        self.model.opt.tolerance.fill_(1e-10)
        self.model.body_quat.assign(
            np.stack([s.m.body_quat for s in lanes]).astype(np.float32)
        )
        if len(sources) > 1 and source.m.geom("tray_relief").id in source.support_ids:
            # MJWarp selects a height-field asset via world-specific geom_dataid.
            # Each release gets its own 25x25 measured topography in a shared asset bank.
            model = self.model
            model.nhfield = len(sources)
            heights = np.concatenate([s.m.hfield_data for s in sources])
            model.nhfielddata = len(heights)
            model.hfield_data = wp.array(heights, dtype=float)
            length = source.m.nhfielddata
            model.hfield_adr = wp.array(np.arange(len(sources)) * length, dtype=int)
            for name in ("hfield_size", "hfield_nrow", "hfield_ncol"):
                old = getattr(model, name)
                setattr(
                    model,
                    name,
                    wp.array(
                        np.repeat(old.numpy(), len(sources), axis=0), dtype=old.dtype
                    ),
                )
            ids = np.stack([s.m.geom_dataid for s in lanes])
            ids[:, source.m.geom("tray_relief").id] = np.repeat(
                np.arange(len(sources)), candidates
            )
            model.geom_dataid.assign(ids)
        for name in ("qpos", "qvel", "qacc_warmstart", "ctrl"):
            getattr(self.data, name).assign(
                np.stack([getattr(s.d, name) for s in lanes]).astype(np.float32)
            )
        mjw.fwd_position(self.model, self.data)
        self.qids = wp.array(source.q_adr, dtype=int)
        self.vids = wp.array(source.v_adr[[4, 3]], dtype=int)
        self.ids = wp.array(source.ids, dtype=int)
        mask = np.zeros(source.m.ngeom, np.int32)
        mask[list(source.support_ids)] = 1
        self.support_ids = wp.array(mask, dtype=int)
        self.targets = wp.zeros((size, len(source.q0) + 2), dtype=float)
        self.xyz = wp.zeros(size, dtype=wp.vec3)
        self.last_xy = wp.zeros(size, dtype=wp.vec2)
        self.loss_xy = wp.zeros(size, dtype=wp.vec2)
        self.friction = wp.zeros(size, dtype=wp.vec2)
        self.flags = wp.zeros((size, 2), dtype=int)
        self.visited = wp.zeros(size, dtype=int)
        self.status = wp.zeros((size, 6), dtype=int)
        self.patch = wp.array(
            [s.patch if s.patch is not None else np.zeros(5) for s in lanes],
            dtype=float,
        )
        self.contacts = wp.array(
            [
                [
                    s.contact_model.sliding,
                    s.contact_model.rolling,
                    s.contact_model.breakaway,
                    s.contact_model.transition_speed,
                ]
                for s in lanes
            ],
            dtype=wp.vec4,
        )
        self.has_nudge = any(s.nudge for s in sources)
        if self.has_nudge:
            self.nudge_spin_ratios = wp.array(
                [s.nudge_spin_ratio for s in lanes], dtype=float
            )
        self._init_worlds(lanes)
        self.broadphase = None
        if rigid:
            from sim.retention_broadphase import RetentionBroadphase
            from sim.retention_tree import SmallTree

            self.broadphase = RetentionBroadphase(self.model, sources, candidates)

            self.tree = SmallTree(source.m, sources)
        # Capture one physical step and reuse it sixteen times per 30 Hz decision.
        with wp.ScopedCapture(device=self.device) as capture:
            if rigid:
                # Compute poses and velocities once for friction and dynamics.
                # Collision must see the updated friction before constraints are built.
                m, d = self.model, self.data
                mjw.kinematics(m, d)
                self.tree.inertia(m, d)
                mjw.factor_m(m, d)
                if not self.tree.simple_servos:
                    mjw.transmission(m, d)
                self.tree.velocity(m, d)
                self._friction()
                self._collide()
                mjw.make_constraint(m, d)
            else:
                self._geometry()
                self._friction()
                mjw.step1(self.model, self.data)
            self._support(1)
            if rigid and self.tree.simple_servos:
                self.tree.step2(self.model, self.data)
            else:
                mjw.step2(self.model, self.data)
        self.substep = capture.graph
        with wp.ScopedCapture(device=self.device) as tick:
            if rigid:
                mjw.kinematics(self.model, self.data)
                self.tree.centers(self.model, self.data)
                self._collide()
            else:
                mjw.fwd_position(self.model, self.data)
            self._state()
            self._support(0)
        self.graph = tick.graph

    @staticmethod
    def _launch(kernel, dim, inputs):
        wp.launch(kernel, dim=dim, inputs=inputs)

    def _init_worlds(self, sources):
        self.worlds = []
        for source in sources:
            world = copy(source)
            for name in (
                "goal",
                "enc",
                "plateau",
                "actions",
                "truth",
                "samples",
                "pitch_queue",
                "roll_queue",
            ):
                setattr(world, name, deepcopy(getattr(source, name)))
            self.worlds.append(world)
        initial = np.zeros((self.size, 6), np.int32)
        initial[:, 1:3] = -1
        self.status.assign(initial)
        self.done = np.zeros(self.size, bool)

    def _collide(self):
        if self.broadphase is None:
            mjw.collision(self.model, self.data)
        else:
            self.broadphase.collide(self.data)

    def _geometry(self):
        mjw.kinematics(self.model, self.data)
        mjw.com_pos(self.model, self.data)
        mjw.com_vel(self.model, self.data)

    def _state(self):
        s, d = self.source, self.data
        th = np.deg2rad(s.grip_rot_deg)
        self._launch(
            _ball_state,
            self.size,
            [
                d.qpos,
                d.qvel,
                d.site_xpos,
                d.site_xmat,
                d.xmat,
                d.subtree_com,
                d.cvel,
                s.face_site,
                s.grip_body,
                int(s.m.body_rootid[s.grip_body]),
                int(s.ball_qadr),
                int(s.ball_vadr),
                wp.vec3(np.cos(th), np.sin(th), 0.0),
                self.contacts,
                self.patch,
                self.xyz,
                self.friction,
                self.visited,
            ],
        )

    def _friction(self):
        self._state()
        self._launch(
            _set_friction,
            (self.size, len(self.source.ids)),
            [self.model.geom_friction, self.ids, self.friction],
        )

    def _support(self, advance):
        s, d = self.source, self.data
        self.flags.zero_()
        self._launch(
            _contacts,
            d.contact.geom.shape[0],
            [
                d.nacon,
                d.contact.geom,
                d.contact.frame,
                d.contact.worldid,
                d.site_xmat,
                s.face_site,
                s.ball_geom,
                s.floor_geom,
                self.support_ids,
                self.flags,
            ],
        )
        self._launch(
            _record,
            self.size,
            [
                self.xyz,
                self.flags,
                self.status,
                d.overflow,
                d.nacon,
                d.naconmax,
                self.last_xy,
                self.loss_xy,
                float(RETENTION_GUARD_RADIUS_MM**2),
                advance,
            ],
        )

    def step(self, actions, start_pulses):
        if len(actions) != self.size or len(start_pulses) != self.size:
            raise ValueError("one action and pulse flag required per world")
        targets = np.zeros(self.targets.shape, np.float32)
        for i, w in enumerate(self.worlds):
            targets[i, : len(w.q0)] = w.q0
            if self.done[i]:
                continue
            a = w._pulse_action(actions[i], start_pulses[i])
            move = w._command_wrist(a)
            targets[i, [4, 3]] += w.wrist_radians_per_count * (w.enc - w.start)
            targets[i, -2:] = move * w.wrist_radians_per_count * HZ
            w.enc += move
        self.targets.assign(targets)
        s, d = self.source, self.data
        if self.has_nudge:
            impulses = np.zeros((self.size, 3), dtype=np.float32)
            for i, w in enumerate(self.worlds):
                if (
                    self.done[i]
                    or not w.nudge
                    or w.nudge_state is not None
                    or w.tick / HZ < w.nudge[0]
                ):
                    continue
                th = np.deg2rad(w.grip_rot_deg)
                dx, dy = np.asarray(w.nudge[1:3]) / 1000
                impulses[i] = [dx * np.cos(th), dx * np.sin(th), -dy]
                speed = np.linalg.norm(w.truth[-1] - w.truth[-7]) * HZ / 6
                w.nudge_state = "stationary" if speed < 2 else "moving"
            if np.any(impulses):
                self._launch(
                    _nudge,
                    self.size,
                    [
                        d.qvel,
                        d.xmat,
                        d.site_xmat,
                        s.grip_body,
                        s.face_site,
                        s.ball_body,
                        int(s.ball_vadr),
                        s.ball_radius,
                        wp.array(impulses, dtype=wp.vec3),
                        self.nudge_spin_ratios,
                    ],
                )
        self.advance_physics()
        state = self.status.numpy()
        xy = self.xyz.numpy()
        lost_worlds = state[:, 3].astype(bool)
        if np.any(lost_worlds & ~self.done):
            xy[lost_worlds, :2] = self.loss_xy.numpy()[lost_worlds]
        last_xy = self.last_xy.numpy()
        visited = self.visited.numpy()
        for i, w in enumerate(self.worlds):
            if self.done[i]:
                continue
            t, last, guard, lost, support, overflow = state[i]
            if overflow:
                raise RuntimeError(
                    f"MJWarp overflow {mjw.OverflowType(int(overflow))!s} in world {i}"
                )
            if not np.isfinite(xy[i]).all():
                raise FloatingPointError(f"non-finite ball state in world {i}")
            w.tick += 1
            w.truth.append(xy[i, :2].astype(float))
            w._observe()
            w._record_low_target()
            if w.hold_reason is not None and w.stop_time is None:
                w.stop_time = (
                    w.tick - int(w.hold_reason in ("encoder", "tracking"))
                ) / HZ
            w.patch_crossed = bool(visited[i])
            dt = w.m.opt.timestep
            w.first_true_guard = guard * dt if guard >= 0 else None
            w.last_support = last * dt if last >= 0 else None
            if last >= 0:
                w.last_contact_xy = last_xy[i].copy()
            if lost:
                if last < 0:
                    raise RuntimeError("ball never achieved support")
                w.fall_s = last * dt if last * dt <= w.horizon_s else None
            self.done[i] = bool(lost or (t * dt >= w.horizon_s - 1e-8 and support))
            if t * dt > w.horizon_s + 2 and not self.done[i]:
                raise RuntimeError("unresolved terminal support")

    def advance_physics(self):
        """Apply staged joint targets and integrate one 30 Hz control interval."""
        self.apply_targets()
        self.integrate()

    def apply_targets(self):
        self._launch(
            _command,
            self.size,
            [
                self.data.qpos,
                self.data.qvel,
                self.targets,
                self.qids,
                self.vids,
                int(self.source.ball_vadr),
            ],
        )

    def integrate(self):
        for _ in range(self.source.n_substeps):
            wp.capture_launch(self.substep)
        wp.capture_launch(self.graph)
