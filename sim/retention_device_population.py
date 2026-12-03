"""Device-resident policy, motor, and observation state for synchronous training releases."""

import numpy as np
import warp as wp

from sim.retention_env import HZ, RETENTION_GUARD_RADIUS_MM
from sim.retention_feedback import INITIAL
from sim.retention_pulse import LOADED_PULSE


@wp.struct
class Lane:
    tick: int
    held: int
    done: int
    latched: int
    pulse: int
    goal: wp.vec2i
    encoder: wp.vec2d
    plateau: wp.vec2d
    delayed: wp.vec2i
    cam_frame: int
    next_frame: wp.float64
    stamp: wp.float64
    samples: int
    position: wp.vec2d
    velocity: wp.vec2d
    score: wp.float64


@wp.struct
class Setup:
    start: wp.vec2i
    initial_goal: wp.vec2i
    lower: wp.vec2i
    upper: wp.vec2i
    delay: int
    radians: wp.vec2d
    horizon: wp.float64
    frames: int


@wp.struct
class Population:
    lanes: wp.array[Lane]
    setups: wp.array[Setup]
    candidates: int
    gains: wp.array2d[wp.float64]
    feedback: wp.array[wp.float64]
    motion: wp.array2d[wp.vec2d]
    waveform: wp.array[int]
    camera: wp.array2d[wp.vec4d]
    truth: wp.array2d[wp.vec2d]
    samples: wp.array2d[wp.vec3d]
    velocities: wp.array2d[wp.vec2]
    q0: wp.array2d[float]
    failed: wp.array[int]
    stop_radius: wp.float64
    dt: wp.float64


@wp.func
def _observed(value: wp.vec2d, scale: float):
    # The controller API provides normalized float32 observations.
    return wp.vec2(value / wp.float64(scale)) * scale


@wp.func
def _control(pop: Population, s: Lane, setup: Setup, w: int, policy: int):
    g = pop.gains
    f = pop.feedback
    now = wp.float64(s.tick) / wp.float64(30)
    age = float(now - s.stamp)
    pos = _observed(s.position, 40.0)
    v = _observed(s.velocity, 80.0)
    mixed = wp.vec2d(v)
    # Last three distinct camera observations (one accepted frame per tick).
    oldest = wp.max(0, s.samples - 3) % 12
    old = pop.samples[w, oldest]
    interval = float(s.stamp - old[0])
    if s.samples >= 2 and interval >= 0.04:
        old_pos = _observed(wp.vec2d(old[1], old[2]), 40.0)
        rate = (pos - old_pos) / interval
        for j in range(2):
            mixed[j] += g[policy, 5] * wp.float64(
                wp.clamp(rate[j], -180.0, 180.0) - v[j]
            )
    speed = _observed(mixed, 80.0)
    pop.velocities[w, s.tick % 5] = speed
    prior = pop.velocities[w, wp.max(0, s.tick - 4) % 5]
    accel = (speed - prior) / (float(wp.clamp(s.tick, 1, 4)) / 30.0)
    margin = g[policy, 3]
    quiet = f[0]
    roll_bias = g[policy, 7]
    count_ok = True
    launch = g.shape[1] >= 15
    robust = g.shape[1] >= 20
    if robust:
        pitch_count = int(wp.rint(s.encoder[1]))
        # Low point of the archived waveform plus the fitted 29-count residual.
        low = pop.waveform[3]
        count_ok = (
            wp.abs(low + 29 - setup.start[1]) <= 10 and wp.abs(low - pitch_count) <= 40
        )
        if not count_ok or (
            now - wp.float64(age) < wp.float64(0.15)
            and wp.float64(wp.length(pos)) > g[policy, 19]
        ):
            margin = wp.float64(41)
        quiet = g[policy, 18]
        roll_bias += (
            f[1]
            * g[policy, 6]
            * (
                g[policy, 16] * (wp.float64(pos[0]) - g[policy, 15])
                + g[policy, 17] * wp.float64(pos[1])
                - f[3] * wp.float64(pos[0])
            )
        )
    if launch and now - wp.float64(age) < wp.float64(0.18):
        margin += g[policy, 12]
    delta = wp.vec2i()
    if wp.float64(wp.dot(speed, speed)) > quiet * quiet:
        for j in range(2):
            predicted = (
                wp.float64(speed[j])
                + f[4 + j] * wp.float64(wp.clamp(accel[j], -160.0, 160.0))
                + f[3] * wp.float64(pos[j])
            )
            gain = f[1] * g[policy, 6] if j == 0 else -f[2]
            bias = roll_bias if j == 0 else (g[policy, 8] if s.pulse >= 0 else f[11])
            desired = wp.clamp(gain * predicted + bias, wp.float64(-11), wp.float64(11))
            encoder = int(wp.rint(s.encoder[j])) - setup.start[j]
            error = desired - wp.float64(encoder)
            target = wp.float64(s.goal[j] - setup.start[j])
            if error > f[6 + j]:
                target = wp.max(
                    wp.float64(encoder) + f[8 + j],
                    desired + wp.float64(5 if j == 0 else 0),
                )
            elif error < -f[6 + j]:
                target = wp.min(
                    wp.float64(encoder)
                    - (f[8] + wp.float64(1) if j == 0 else wp.float64(34)),
                    desired - wp.float64(7 if j == 0 else 29),
                )
            delta[j] = wp.clamp(
                int(wp.rint(target)) + setup.start[j] - s.goal[j], -2, 2
            )
    request = wp.max(2314, s.goal[1] + delta[1])
    pulse = s.pulse
    if pulse < 0:
        approach = wp.vec2d(pos) + mixed * (g[policy, 4] + wp.float64(wp.max(age, 0.0)))
        allowed = (
            wp.max(wp.float64(wp.length(pos)), wp.length(approach))
            < wp.float64(40) - margin
        )
        trigger = mixed[1] + g[policy, 1] * wp.float64(pos[1]) > g[policy, 0]
        if s.goal[1] == 2315 and now >= g[policy, 2] and allowed and trigger:
            pulse = s.tick
        elif now < wp.float64(0.35) or (allowed and trigger):
            request = 2315
    delta[1] = wp.clamp(request - s.goal[1], -2, 2)
    if not count_ok and pulse < 0:
        delta[1] = 0
    if launch and now < g[policy, 10] + g[policy, 14]:
        offset = g[policy, 9] if now < g[policy, 10] else g[policy, 13]
        target = wp.clamp(
            wp.float64(setup.initial_goal[0])
            + offset
            + g[policy, 11] * wp.float64(v[0]),
            wp.float64(2076),
            wp.float64(2106),
        )
        delta[0] = wp.clamp(int(wp.rint(target)) - s.goal[0], -2, 2)
    return delta, pulse


@wp.kernel
def _targets(pop: Population, targets: wp.array2d[float]):
    w = wp.tid()
    release = w // pop.candidates
    setup = pop.setups[release]
    s = pop.lanes[w]
    for j in range(pop.q0.shape[1]):
        targets[w, j] = pop.q0[release, j]
    targets[w, 5] = 0.0
    targets[w, 6] = 0.0
    if s.done != 0:
        return
    delta = wp.vec2i()
    if s.held == 0:
        delta, pulse = _control(pop, s, setup, w, w % pop.candidates)
        s.pulse = pulse
    phase = s.tick - s.pulse
    if s.pulse >= 0 and phase < pop.waveform.shape[0]:
        delta[1] = wp.clamp(pop.waveform[phase] - s.goal[1], -2, 2)
    else:
        delta[1] = wp.clamp(wp.max(2314, s.goal[1] + delta[1]) - s.goal[1], -2, 2)
    enc = wp.vec2i(int(wp.rint(s.encoder[0])), int(wp.rint(s.encoder[1])))
    if enc[0] < 2078 or enc[0] > 2104 or wp.abs(enc[1] - setup.start[1]) > 12:
        s.held = 1
    if s.held == 0:
        goal = wp.vec2i(
            wp.clamp(s.goal[0] + delta[0], setup.lower[0], setup.upper[0]),
            wp.clamp(s.goal[1] + delta[1], setup.lower[1], setup.upper[1]),
        )
        if wp.abs(goal[0] - enc[0]) > 32 or wp.abs(goal[1] - enc[1]) > 42:
            s.held = 1
        else:
            s.goal = goal
    motor = s.goal
    if setup.delay:
        motor[1] = s.delayed[0]
        s.delayed[0] = s.goal[1] if setup.delay == 1 else s.delayed[1]
        s.delayed[1] = s.goal[1]
    for j in range(2):
        target = wp.float64(motor[j])
        gap = target - s.plateau[j]
        if gap >= pop.motion[release, 0][j]:
            s.plateau[j] = target - pop.motion[release, 2][j]
        elif gap <= -pop.motion[release, 1][j]:
            s.plateau[j] = target + pop.motion[release, 3][j]
        move = pop.motion[release, 4][j] * (s.plateau[j] - s.encoder[j])
        axis = 4 - j
        targets[w, axis] = pop.q0[release, axis] + float(
            (s.encoder[j] - wp.float64(setup.start[j])) * setup.radians[j]
        )
        targets[w, 5 + j] = float(move * setup.radians[j] * wp.float64(30))
        s.encoder[j] += move
    pop.lanes[w] = s


@wp.kernel
def _park_finished(
    lanes: wp.array[Lane],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    ball_q: int,
    ball_v: int,
):
    w = wp.tid()
    if lanes[w].done:
        # Completed lanes are absorbing and have already frozen their scores.
        # Keep the spent ball clear of other geoms while live lanes finish.
        qpos[w, ball_q + 2] = 2.0
        for j in range(6):
            qvel[w, ball_v + j] = 0.0


@wp.kernel
def _observe(
    pop: Population,
    status: wp.array2d[int],
    xyz: wp.array[wp.vec3],
    loss: wp.array[wp.vec2],
):
    w = wp.tid()
    release = w // pop.candidates
    setup = pop.setups[release]
    s = pop.lanes[w]
    if status[w, 5] != 0:
        wp.atomic_max(pop.failed, 0, 1)
    if s.done != 0:
        return
    s.tick += 1
    t = s.tick
    now = wp.float64(t) / wp.float64(30)
    p = xyz[w]
    if not wp.isfinite(p):
        wp.atomic_max(pop.failed, 0, 1)
    position = wp.vec2d(wp.float64(p[0]), wp.float64(p[1]))
    lost = status[w, 3] != 0
    if lost:
        position = wp.vec2d(loss[w])
    pop.truth[w, t % 16] = position
    if now + wp.float64(1.0e-10) >= s.next_frame:
        frame = pop.camera[release, s.cam_frame % setup.frames]
        stamp = s.next_frame - frame[1]
        s.next_frame += frame[0]
        s.cam_frame += 1
        if stamp > s.stamp:
            lag = wp.clamp(
                (now - stamp) * wp.float64(30), wp.float64(0), wp.float64(15)
            )
            k = int(lag)
            a = pop.truth[w, (t - k + 16) % 16]
            b = pop.truth[w, (t - wp.min(k + 1, 15) + 16) % 16]
            s.position = (
                a + (lag - wp.float64(k)) * (b - a) + wp.vec2d(frame[2], frame[3])
            )
            pop.samples[w, s.samples % 12] = wp.vec3d(
                stamp, s.position[0], s.position[1]
            )
            s.stamp = stamp
            s.samples += 1
            count = wp.int32(0)
            total = wp.float64(0)
            first = stamp
            for j in range(wp.min(s.samples, 12)):
                i = (s.samples - 1 - j) % 12
                sample = pop.samples[w, i]
                if sample[0] < stamp - wp.float64(0.24):
                    break
                first = sample[0]
                total += sample[0]
                count += 1
            if count >= 3 and stamp - first >= wp.float64(0.12):
                mean = total / wp.float64(count)
                numerator = wp.vec2d()
                denominator = wp.float64(0)
                for j in range(count):
                    sample = pop.samples[w, (s.samples - 1 - j) % 12]
                    dt = sample[0] - mean
                    numerator += dt * wp.vec2d(sample[1], sample[2])
                    denominator += dt * dt
                s.velocity = numerator / denominator
            if wp.length(s.position) >= pop.stop_radius:
                s.held = 1
    if now - s.stamp > wp.float64(0.25):
        s.held = 1
    if s.goal[1] < 2314 and s.held != 0:
        s.latched = 1
    if lost:
        if status[w, 1] < 0:
            wp.atomic_max(pop.failed, 0, 2)
        s.score = wp.min(wp.float64(status[w, 1]) * pop.dt, setup.horizon)
        s.done = 1
    elif (
        wp.float64(status[w, 0]) * pop.dt >= setup.horizon - wp.float64(1.0e-8)
        and status[w, 4] != 0
    ):
        s.done = 1
    if now > setup.horizon + wp.float64(2) and s.done == 0:
        wp.atomic_max(pop.failed, 0, 3)
    pop.lanes[w] = s


def create_population(batch, sources, policy):
    p = Population()
    candidates = len(policy)
    p.candidates = candidates
    p.gains = wp.array(policy, dtype=wp.float64)
    p.feedback = wp.array(INITIAL, dtype=wp.float64)
    p.waveform = wp.array(LOADED_PULSE, dtype=int)
    p.motion = wp.array(np.stack([s.pars for s in sources]), dtype=wp.vec2d)
    p.q0 = wp.array(np.stack([s.q0 for s in sources]), dtype=float)
    p.stop_radius = RETENTION_GUARD_RADIUS_MM
    p.dt = batch.source.m.opt.timestep
    setup = np.zeros(len(sources), dtype=Setup.numpy_dtype())
    state = np.zeros(len(sources), dtype=Lane.numpy_dtype())
    cams = np.zeros((len(sources), max(len(s.camera[0]) for s in sources), 4))
    samples = np.zeros((len(sources), 12, 3))
    truth = np.zeros((len(sources), 16, 2))
    for i, w in enumerate(sources):
        for field, value in {
            "start": w.start,
            "initial_goal": w.goal,
            "lower": w.goal_low,
            "upper": w.goal_high,
            "delay": len(w.pitch_queue),
            "radians": w.wrist_radians_per_count,
            "horizon": w.horizon_s,
            "frames": len(w.camera[0]),
        }.items():
            setup[field][i] = value
        stamp, position = w.samples[-1]
        for field, value in {
            "held": w.hold_reason is not None,
            "pulse": -1,
            "goal": w.goal,
            "encoder": w.enc,
            "plateau": w.plateau,
            "delayed": w.goal[1],
            "cam_frame": w.frame,
            "next_frame": w.next_frame,
            "stamp": stamp,
            "samples": 1,
            "position": position,
            "velocity": w.est_v,
            "score": w.horizon_s,
        }.items():
            state[field][i] = value
        cams[i, : len(w.camera[0])] = np.column_stack(w.camera)
        samples[i, 0] = [stamp, *position]
        truth[i] = np.array(w.truth)
    p.setups = wp.array(setup, dtype=Setup)
    p.lanes = wp.array(np.repeat(state, candidates), dtype=Lane)
    p.camera = wp.array(cams, dtype=wp.vec4d)
    p.truth = wp.array(np.repeat(truth, candidates, axis=0), dtype=wp.vec2d)
    p.samples = wp.array(np.repeat(samples, candidates, axis=0), dtype=wp.vec3d)
    p.velocities = wp.zeros((batch.size, 5), dtype=wp.vec2)
    p.failed = wp.zeros(1, dtype=int)
    return p


def device_scores(batch, sources, policy):
    p = create_population(batch, sources, policy)
    candidates = len(policy)
    with wp.ScopedCapture(device=batch.device) as before:
        wp.launch(_targets, batch.size, inputs=[p, batch.targets])
        batch.apply_targets()
        wp.launch(
            _park_finished,
            batch.size,
            inputs=[
                p.lanes,
                batch.data.qpos,
                batch.data.qvel,
                int(batch.source.ball_qadr),
                int(batch.source.ball_vadr),
            ],
        )
    with wp.ScopedCapture(device=batch.device) as after:
        wp.launch(
            _observe, batch.size, inputs=[p, batch.status, batch.xyz, batch.loss_xy]
        )
    limit = int(np.ceil(max(w.horizon_s for w in sources) * HZ))
    for t in range(1, limit + 2 * HZ + 2):
        wp.capture_launch(before.graph)
        batch.integrate()
        wp.capture_launch(after.graph)
        if t % 30 and t != limit:
            continue
        state = p.lanes.numpy()
        if batch.broadphase is not None and batch.broadphase.outside.numpy()[0]:
            return None
        error = p.failed.numpy()[0]
        if error and batch.broadphase is not None:
            return None
        if error:
            raise RuntimeError(f"device population physics error {error}")
        if state["done"].all():
            return (
                np.stack((state["score"], state["latched"]), axis=-1)
                .reshape(len(sources), candidates, 2)
                .transpose(1, 0, 2)
            )
    raise RuntimeError("unresolved terminal support in device population")
